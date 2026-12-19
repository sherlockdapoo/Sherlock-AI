const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {spawn} = require("node:child_process");
const crypto = require("node:crypto");
const http = require("node:http");

const root = path.join(__dirname, "..");
const preflight = path.join(root, "scripts", "cloud-training-preflight.cjs");
const index = JSON.parse(fs.readFileSync(path.join(root, "data/public-conversation-v2.1/range-index.json"), "utf8"));
const indexSha256 = crypto.createHash("sha256").update(JSON.stringify(index)).digest("hex");
const datasetRevision = index.dataset_revision;
const compatibility = index.model_compatibility;
const metricsDocument = {
  schema:"sherlock-ai-cloud-metrics",schema_version:1,updated_at:"2026-12-14T00:00:00.000Z",
  status:{status:"idle",dataset_revision:datasetRevision,model_compatibility:compatibility,training_series_id:77},
  history:[]
};

function runPreflight(base, options = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [preflight], {
      cwd:root,
      env:{
        ...process.env,
        HF_TOKEN:"test-hf-token-for-private-repo",
        SH_CLOUD_ALLOW_FRESH_MODEL:options.allowFreshModel ? "1" : "0",
        SH_CLOUD_RESUME:options.resumePath || "",
        HF_API_BASE_URL:base+"/api",
        HF_RESOLVE_BASE_URL:base
      },
      stdio:["ignore","pipe","pipe"]
    });
    let stdout="",stderr="";
    child.stdout.on("data",chunk=>{stdout+=chunk;});
    child.stderr.on("data",chunk=>{stderr+=chunk;});
    const timeout=setTimeout(()=>child.kill("SIGKILL"),5*60*1000);
    child.on("error",error=>{clearTimeout(timeout);reject(error);});
    child.on("close",code=>{
      clearTimeout(timeout);
      if(code!==0)return reject(new Error("Preflight exited "+code+"\n"+stderr+"\n"+stdout.slice(-12000)));
      try{resolve(JSON.parse(stdout.trim().split(/\r?\n/).at(-1)));}
      catch(error){reject(new Error("Preflight did not emit JSON: "+error.message+"\n"+stdout));}
    });
  });
}

function mockHuggingFace(checkpoint, options={}) {
  const calls=[];
  const server=http.createServer(async(req,res)=>{
    for await(const _ of req){}
    calls.push({method:req.method,url:req.url,authorization:req.headers.authorization});
    const json=(status,value)=>{res.writeHead(status,{"Content-Type":"application/json"});res.end(JSON.stringify(value));};
    if(req.url==="/api/models/Sherlockpoo/sherlock-ai-v2-1-checkpoints"){
      json(200,{private:true});return;
    }
    if(req.url==="/api/datasets/Sherlockpoo/sherlock-ai-v2-1-metrics"){
      json(200,{private:options.metricsPrivate===true});return;
    }
    if(req.url==="/datasets/Sherlockpoo/sherlock-ai-v2-1-metrics/resolve/main/metrics.json"){
      json(200,options.metricsDocument||metricsDocument);return;
    }
    if(req.url==="/Sherlockpoo/sherlock-ai-v2-1-checkpoints/resolve/main/v2.1/latest/checkpoint.json"){
      if(!checkpoint){json(404,{error:"Entry not found"});return;}
      json(200,checkpoint);return;
    }
    if(req.url==="/Sherlockpoo/sherlock-ai-v2-1-checkpoints/resolve/main/v2.1/previous/checkpoint.json"){
      if(!options.previousCheckpoint){json(404,{error:"Entry not found"});return;}
      json(200,options.previousCheckpoint);return;
    }
    json(404,{error:"Not found"});
  });
  return new Promise(resolve=>server.listen(0,"127.0.0.1",()=>resolve({
    server,base:"http://127.0.0.1:"+server.address().port,calls
  })));
}

test("read-only preflight verifies V2.1 corpus when fresh-model approval is explicit",{timeout:1000000},async()=>{
  const mock=await mockHuggingFace(null);
  try{
    const result=await runPreflight(mock.base,{allowFreshModel:true});
    assert.equal(result.event,"cloud-training-preflight-passed");
    assert.equal(result.readOnly,true);
    assert.equal(result.noTrainingStarted,true);
    assert.equal(result.noCheckpointWrites,true);
    assert.equal(result.corpus.revision,datasetRevision);
    assert.equal(result.corpus.trainRecords,47650);
    assert.equal(result.corpus.validationRecords,3983);
    assert.equal(result.corpus.totalRecords,51633);
    assert.equal(result.corpus.totalShards,96);
    assert.ok(result.corpus.indexedRanges>0);
    assert.ok(result.corpus.maxRangeBytes<=65536);
    assert.deepEqual(result.trainingConfig,{
      backend:"cpu",optimizer:"adamw",batchSize:32,learningRate:0.0005,
      weightDecay:0.0001,trainingLimit:"time-limited; no early-stopping gate"
    });
    assert.equal(result.checkpoint.available,false);
    assert.equal(result.checkpoint.metrics.repository,"Sherlockpoo/sherlock-ai-v2-1-metrics");
    assert.equal(result.checkpoint.metrics.public,true);
    assert.equal(result.requiresFreshModelApproval,false);
    assert.equal(result.freshModelApprovalGranted,true);
    assert.ok(mock.calls.every(call=>call.method==="GET"),"preflight must be read-only");
    const checkpointCall=mock.calls.find(call=>call.url.startsWith("/api/models/"));
    assert.equal(checkpointCall.authorization,"Bearer test-hf-token-for-private-repo");
    const publicCalls=mock.calls.filter(call=>call.url.startsWith("/api/datasets/")||call.url.startsWith("/datasets/"));
    assert.ok(publicCalls.every(call=>!call.authorization),"public metrics reads must not require a token");
  }finally{await new Promise(resolve=>mock.server.close(resolve));}
});

test("preflight blocks a fresh model when no compatible checkpoint or explicit approval exists",{timeout:1000000},async()=>{
  const mock=await mockHuggingFace(null);
  try{
    await assert.rejects(runPreflight(mock.base),/Fresh-model training is blocked unless allow_fresh_model is explicitly approved/);
  }finally{await new Promise(resolve=>mock.server.close(resolve));}
});

test("explicit fresh-model approval permits bootstrap when both private checkpoint slots are incompatible",{timeout:1000000},async()=>{
  const mock=await mockHuggingFace({corrupt:true},{previousCheckpoint:{alsoCorrupt:true}});
  try{
    const result=await runPreflight(mock.base,{allowFreshModel:true});
    assert.equal(result.checkpoint.available,false);
    assert.match(result.checkpoint.reason,/previous checkpoint failed validation/);
    assert.equal(result.freshModelApprovalGranted,true);
  }finally{await new Promise(resolve=>mock.server.close(resolve));}
});

test("manual checkpoint recovery still verifies private and public Hugging Face stores",{timeout:1000000},async()=>{
  const directory=fs.mkdtempSync(path.join(root,"tests",".manual-resume-metrics-"));
  const resumePath=path.join(directory,"checkpoint.json");
  fs.writeFileSync(resumePath,JSON.stringify({placeholder:true}));
  const mock=await mockHuggingFace(null,{metricsPrivate:true});
  try{
    await assert.rejects(
      runPreflight(mock.base,{resumePath}),
      /V2\.1 metrics repository must be public/
    );
    assert.ok(mock.calls.some(call=>call.url==="/api/models/Sherlockpoo/sherlock-ai-v2-1-checkpoints"));
    assert.ok(mock.calls.some(call=>call.url==="/api/datasets/Sherlockpoo/sherlock-ai-v2-1-metrics"));
  }finally{
    await new Promise(resolve=>mock.server.close(resolve));
    fs.rmSync(directory,{recursive:true,force:true});
  }
});

test("preflight rejects a metrics repository that is not public",{timeout:1000000},async()=>{
  const mock=await mockHuggingFace(null,{metricsPrivate:true});
  try{await assert.rejects(runPreflight(mock.base),/V2.1 metrics repository must be public/);}
  finally{await new Promise(resolve=>mock.server.close(resolve));}
});

test("read-only preflight validates an existing V2.1 latest checkpoint without changing it",{timeout:1000000},async()=>{
  const modelBytes=Buffer.alloc(167008*3*4,7);
  const modelHash=crypto.createHash("sha256").update(modelBytes).digest("hex");
  const checkpoint={
    schema:"sherlock-cloud-checkpoint",schema_version:1,checkpoint_version:12,
    dataset_revision:datasetRevision,model_compatibility:compatibility,dataset_index_sha256:indexSha256,
    parameter_count:167008,model_buffer_bytes:modelBytes.length,model_buffer_sha256:modelHash,
    model_buffer_base64:modelBytes.toString("base64"),
    metadata:{optimizer:"adamw",learningRate:0.0005,steps:42},saved_at:"2026-12-13T00:00:00.000Z"
  };
  const mock=await mockHuggingFace(checkpoint);
  try{
    const result=await runPreflight(mock.base);
    assert.equal(result.checkpoint.available,true);
    assert.equal(result.checkpoint.steps,42);
    assert.equal(result.checkpoint.optimizer,"adamw");
    assert.equal(result.checkpoint.sha256,modelHash);
    assert.equal(result.requiresFreshModelApproval,false);
    assert.ok(mock.calls.every(call=>call.method==="GET"),"checkpoint validation must remain read-only");
  }finally{await new Promise(resolve=>mock.server.close(resolve));}
});

test("preflight accepts and validates an explicitly selected manual resume artifact", {timeout:1000000}, async () => {
  const directory=fs.mkdtempSync(path.join(root,"tests",".manual-resume-"));
  const resumePath=path.join(directory,"checkpoint.json");
  const modelBytes=Buffer.alloc(167008*3*4,9);
  const checkpoint={
    schema:"sherlock-cloud-checkpoint",schema_version:1,checkpoint_version:12,
    dataset_revision:datasetRevision,model_compatibility:compatibility,dataset_index_sha256:indexSha256,
    parameter_count:167008,model_buffer_bytes:modelBytes.length,
    model_buffer_sha256:crypto.createHash("sha256").update(modelBytes).digest("hex"),
    model_buffer_base64:modelBytes.toString("base64"),
    metadata:{optimizer:"adamw",learningRate:0.0005,steps:88},saved_at:"2026-12-15T00:00:00.000Z"
  };
  fs.writeFileSync(resumePath,JSON.stringify(checkpoint));
  const mock=await mockHuggingFace(null);
  try{
    const result=await runPreflight(mock.base,{resumePath});
    assert.equal(result.checkpoint.available,true);
    assert.equal(result.checkpoint.source,"manual-artifact");
    assert.equal(result.checkpoint.steps,88);
    assert.equal(result.requiresFreshModelApproval,false);
    assert.equal(result.freshModelApprovalGranted,false);
  }finally{
    await new Promise(resolve=>mock.server.close(resolve));
    fs.rmSync(directory,{recursive:true,force:true});
  }
});

const previousFallbackBytes = Buffer.alloc(167008*3*4,7);
const previousFallbackHash = crypto.createHash("sha256").update(previousFallbackBytes).digest("hex");
const previousFallbackCheckpoint = {
  schema:"sherlock-cloud-checkpoint",schema_version:1,checkpoint_version:12,
  dataset_revision:datasetRevision,model_compatibility:compatibility,dataset_index_sha256:indexSha256,
  parameter_count:167008,model_buffer_bytes:previousFallbackBytes.length,model_buffer_sha256:previousFallbackHash,
  model_buffer_base64:previousFallbackBytes.toString("base64"),
  metadata:{optimizer:"adamw",learningRate:0.0005,steps:42},saved_at:"2026-12-13T00:00:00.000Z"
};

test("preflight falls back to the previous compatible checkpoint when latest is missing", {timeout:1000000}, async()=>{
  const mock=await mockHuggingFace(null,{previousCheckpoint:previousFallbackCheckpoint});
  try{
    const result=await runPreflight(mock.base);
    assert.equal(result.checkpoint.available,true);
    assert.equal(result.checkpoint.source,"previous");
    assert.equal(result.checkpoint.fallback,true);
    assert.equal(result.checkpoint.steps,42);
    assert.equal(result.requiresFreshModelApproval,false);
    assert.ok(mock.calls.some(call=>call.url.endsWith("/latest/checkpoint.json")));
    assert.ok(mock.calls.some(call=>call.url.endsWith("/previous/checkpoint.json")));
  }finally{await new Promise(resolve=>mock.server.close(resolve));}
});

test("preflight falls back when latest is incompatible but previous is valid", {timeout:1000000}, async()=>{
  const invalid={...previousFallbackCheckpoint,dataset_revision:"wrong-dataset-revision"};
  const mock=await mockHuggingFace(invalid,{previousCheckpoint:previousFallbackCheckpoint});
  try{
    const result=await runPreflight(mock.base);
    assert.equal(result.checkpoint.source,"previous");
    assert.equal(result.checkpoint.steps,42);
    assert.equal(result.requiresFreshModelApproval,false);
  }finally{await new Promise(resolve=>mock.server.close(resolve));}
});

test("preflight fails closed when both latest and previous checkpoints are invalid", {timeout:1000000}, async()=>{
  const invalid={...previousFallbackCheckpoint,dataset_revision:"wrong-dataset-revision"};
  const mock=await mockHuggingFace(invalid,{previousCheckpoint:invalid});
  try{
    await assert.rejects(runPreflight(mock.base),/previous checkpoint failed validation/);
  }finally{await new Promise(resolve=>mock.server.close(resolve));}
});
