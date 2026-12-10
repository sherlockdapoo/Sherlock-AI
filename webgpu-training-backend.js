/* Sherlock AI WebGPU training backend. CPU remains the reference/fallback. */
(function (root) {
  "use strict";
  const VOCAB=1024, CONTEXT=48, EMBED=12, INPUT=576, HIDDEN=96;
  const W1=12288, B1=67584, W2=67680, B2=165984, PARAMS=167008;
  const WG=64, NORM_WG=256;
  const shadersFor=(batch,vocab)=>{
    const h=[
      "const VOCAB:u32=1024u;","const CONTEXT:u32=48u;","const EMBED:u32=12u;",
      "const INPUT:u32=576u;","const HIDDEN:u32=96u;","const BATCH:u32="+batch+"u;",
      "const VOCAB_SIZE:u32="+vocab+"u;","const W1:u32=12288u;","const B1:u32=67584u;",
      "const W2:u32=67680u;","const B2:u32=165984u;","const PARAMS:u32=167008u;"
    ].join("\n")+"\n";
    const s={};
    s.forwardHidden=h+[
      "@group(0) @binding(0) var<storage,read> p:array<f32>;",
      "@group(0) @binding(1) var<storage,read> x:array<u32>;",
      "@group(0) @binding(2) var<storage,read_write> z:array<f32>;",
      "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>){",
      "let i=g.x;if(i>=BATCH*HIDDEN){return;}let b=i/HIDDEN;let k=i%HIDDEN;",
      "var sum=p[B1+k];let row=W1+k*INPUT;",
      "for(var j=0u;j<INPUT;j=j+1u){let t=x[b*CONTEXT+j/EMBED];let d=j%EMBED;sum=sum+p[t*EMBED+d]*p[row+j];}",
      "z[i]=sum;}"
    ].join("\n");
    s.forwardOutput=h+[
      "@group(0) @binding(0) var<storage,read> p:array<f32>;",
      "@group(0) @binding(1) var<storage,read> z:array<f32>;",
      "@group(0) @binding(2) var<storage,read> mask:array<f32>;",
      "@group(0) @binding(3) var<storage,read_write> logits:array<f32>;",
      "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>){",
      "let i=g.x;if(i>=BATCH*VOCAB_SIZE){return;}let b=i/VOCAB_SIZE;let c=i%VOCAB_SIZE;",
      "var sum=p[B2+c];let row=W2+c*HIDDEN;",
      "for(var k=0u;k<HIDDEN;k=k+1u){sum=sum+p[row+k]*max(z[b*HIDDEN+k],0.0)*mask[b*HIDDEN+k];}",
      "logits[i]=sum;}"
    ].join("\n");
    s.softmax=h+[
      "@group(0) @binding(0) var<storage,read> logits:array<f32>;",
      "@group(0) @binding(1) var<storage,read> targets:array<u32>;",
      "@group(0) @binding(2) var<storage,read_write> probs:array<f32>;",
      "@group(0) @binding(3) var<storage,read_write> losses:array<f32>;",
      "@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) g:vec3<u32>){",
      "let b=g.x;if(b>=BATCH){return;}var m=-3.402823e+38;",
      "for(var c=0u;c<VOCAB_SIZE;c=c+1u){m=max(m,logits[b*VOCAB_SIZE+c]);}",
      "var sum=0.0;for(var c=0u;c<VOCAB_SIZE;c=c+1u){let e=exp(logits[b*VOCAB_SIZE+c]-m);probs[b*VOCAB_SIZE+c]=e;sum=sum+e;}",
      "let inv=1.0/max(sum,1.0e-20);for(var c=0u;c<VOCAB_SIZE;c=c+1u){probs[b*VOCAB_SIZE+c]=probs[b*VOCAB_SIZE+c]*inv;}",
      "losses[b]=-log(max(probs[b*VOCAB_SIZE+targets[b]],1.0e-9));}"
    ].join("\n");
    s.hiddenDelta=h+[
      "@group(0) @binding(0) var<storage,read> p:array<f32>;",
      "@group(0) @binding(1) var<storage,read> probs:array<f32>;",
      "@group(0) @binding(2) var<storage,read> targets:array<u32>;",
      "@group(0) @binding(3) var<storage,read> z:array<f32>;",
      "@group(0) @binding(4) var<storage,read> mask:array<f32>;",
      "@group(0) @binding(5) var<storage,read_write> deltaH:array<f32>;",
      "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>){",
      "let i=g.x;if(i>=BATCH*HIDDEN){return;}let b=i/HIDDEN;let k=i%HIDDEN;",
      "if(z[i]<=0.0){deltaH[i]=0.0;return;}var sum=0.0;",
      "for(var c=0u;c<VOCAB_SIZE;c=c+1u){let d=probs[b*VOCAB_SIZE+c]-select(0.0,1.0,c==targets[b]);sum=sum+d*p[W2+c*HIDDEN+k];}",
      "deltaH[i]=sum*mask[i];}"
    ].join("\n");
    s.inputGradient=h+[
      "@group(0) @binding(0) var<storage,read> p:array<f32>;",
      "@group(0) @binding(1) var<storage,read> deltaH:array<f32>;",
      "@group(0) @binding(2) var<storage,read_write> dx:array<f32>;",
      "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>){",
      "let i=g.x;if(i>=BATCH*INPUT){return;}let b=i/INPUT;let j=i%INPUT;var sum=0.0;",
      "for(var k=0u;k<HIDDEN;k=k+1u){sum=sum+deltaH[b*HIDDEN+k]*p[W1+k*INPUT+j];}dx[i]=sum;}"
    ].join("\n");
    s.gradEmbedding=h+[
      "@group(0) @binding(0) var<storage,read> x:array<u32>;",
      "@group(0) @binding(1) var<storage,read> dx:array<f32>;",
      "@group(0) @binding(2) var<storage,read_write> eg:array<f32>;",
      "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>){",
      "let i=g.x;if(i>=BATCH*VOCAB_SIZE*EMBED){return;}let b=i/(VOCAB_SIZE*EMBED);let q=i%(VOCAB_SIZE*EMBED);",
      "let token=q/EMBED;let dim=q%EMBED;var sum=0.0;",
      "for(var slot=0u;slot<CONTEXT;slot=slot+1u){if(x[b*CONTEXT+slot]==token){sum=sum+dx[b*INPUT+slot*EMBED+dim];}}",
      "eg[b*PARAMS+token*EMBED+dim]=sum;}"
    ].join("\n");
    s.gradW1=h+[
      "@group(0) @binding(0) var<storage,read> p:array<f32>;",
      "@group(0) @binding(1) var<storage,read> x:array<u32>;",
      "@group(0) @binding(2) var<storage,read> deltaH:array<f32>;",
      "@group(0) @binding(3) var<storage,read_write> eg:array<f32>;",
      "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>){",
      "let i=g.x;let width=W2-W1;if(i>=BATCH*width){return;}let b=i/width;let q=i%width;let pIndex=W1+q;var value=0.0;",
      "if(pIndex<B1){let rel=pIndex-W1;let k=rel/INPUT;let j=rel%INPUT;let token=x[b*CONTEXT+j/EMBED];value=deltaH[b*HIDDEN+k]*p[token*EMBED+j%EMBED];}",
      "else{let k=pIndex-B1;value=deltaH[b*HIDDEN+k];}eg[b*PARAMS+pIndex]=value;}"
    ].join("\n");
    s.gradW2=h+[
      "@group(0) @binding(0) var<storage,read> z:array<f32>;",
      "@group(0) @binding(1) var<storage,read> mask:array<f32>;",
      "@group(0) @binding(2) var<storage,read> probs:array<f32>;",
      "@group(0) @binding(3) var<storage,read> targets:array<u32>;",
      "@group(0) @binding(4) var<storage,read_write> eg:array<f32>;",
      "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>){",
      "let i=g.x;let width=PARAMS-W2;if(i>=BATCH*width){return;}let b=i/width;let q=i%width;let pIndex=W2+q;var value=0.0;",
      "if(pIndex<B2){let rel=pIndex-W2;let c=rel/HIDDEN;let k=rel%HIDDEN;if(c>=VOCAB_SIZE){eg[b*PARAMS+pIndex]=0.0;return;}let d=probs[b*VOCAB_SIZE+c]-select(0.0,1.0,c==targets[b]);value=d*max(z[b*HIDDEN+k],0.0)*mask[b*HIDDEN+k];}",
      "else{let c=pIndex-B2;if(c>=VOCAB_SIZE){eg[b*PARAMS+pIndex]=0.0;return;}value=probs[b*VOCAB_SIZE+c]-select(0.0,1.0,c==targets[b]);}eg[b*PARAMS+pIndex]=value;}"
    ].join("\n");
    s.reduceGradient=h+[
      "@group(0) @binding(0) var<storage,read> eg:array<f32>;",
      "@group(0) @binding(1) var<storage,read_write> grad:array<f32>;",
      "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>){",
      "let p=g.x;if(p>=PARAMS){return;}",
      "if(p<W1&&p>=VOCAB_SIZE*EMBED){grad[p]=0.0;return;}",
      "if(p>=W2&&p<B2){if(p-W2>=VOCAB_SIZE*HIDDEN){grad[p]=0.0;return;}}",
      "if(p>=B2){if(p-B2>=VOCAB_SIZE){grad[p]=0.0;return;}}",
      "var sum=0.0;for(var b=0u;b<BATCH;b=b+1u){sum=sum+eg[b*PARAMS+p];}grad[p]=sum/f32(BATCH);}"
    ].join("\n");
    const activeFn=[
      "fn active(p:u32)->bool{",
      "if(p<W1){return p<VOCAB_SIZE*EMBED;}",
      "if(p<W2){return true;}",
      "if(p<B2){return p-W2<VOCAB_SIZE*HIDDEN;}",
      "return p-B2<VOCAB_SIZE;}"
    ].join("\n");
    s.normPartials=h+"var<workgroup> part:array<f32,256>;\n"+
      "@group(0) @binding(0) var<storage,read> grad:array<f32>;\n"+
      "@group(0) @binding(1) var<storage,read_write> sums:array<f32>;\n"+activeFn+
      "\n@compute @workgroup_size(256) fn main(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_id) local:vec3<u32>,@builtin(global_invocation_id) global:vec3<u32>){"+
      "let lane=local.x;let p=global.x;var v=0.0;if(p<PARAMS&&active(p)){v=grad[p]*grad[p];}part[lane]=v;workgroupBarrier();"+
      "var stride=128u;loop{if(lane<stride){part[lane]=part[lane]+part[lane+stride];}workgroupBarrier();if(stride==1u){break;}stride=stride/2u;}"+
      "if(lane==0u){sums[group.x]=part[0];}}";
    s.normFinalize=h+"const PARTIAL_COUNT:u32="+Math.ceil(PARAMS/NORM_WG)+"u;\n"+
      "@group(0) @binding(0) var<storage,read> sums:array<f32>;\n"+
      "@group(0) @binding(1) var<storage,read_write> clip:array<f32>;\n"+
      "@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) g:vec3<u32>){if(g.x!=0u){return;}var sum=0.0;for(var i=0u;i<PARTIAL_COUNT;i=i+1u){sum=sum+sums[i];}let n=sqrt(sum);if(n>5.0){clip[0]=5.0/n;}else{clip[0]=1.0;}}";
    s.optimizer=h+"@group(0) @binding(0) var<storage,read_write> p:array<f32>;\n"+
      "@group(0) @binding(1) var<storage,read_write> m:array<f32>;\n"+
      "@group(0) @binding(2) var<storage,read_write> v:array<f32>;\n"+
      "@group(0) @binding(3) var<storage,read> grad:array<f32>;\n"+
      "@group(0) @binding(4) var<storage,read> clip:array<f32>;\n"+
      "@group(0) @binding(5) var<storage,read> settings:array<f32>;\n"+activeFn+
      "\n@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>){let i=g.x;if(i>=PARAMS||!active(i)){return;}"+
      "let d=grad[i]*clip[0];let nm=0.9*m[i]+0.1*d;let nv=0.999*v[i]+0.001*d*d;m[i]=nm;v[i]=nv;"+
      "let update=settings[0]*nm/(sqrt(nv)+settings[1]);var decay=0.0;"+
      "if(settings[2]>0.0&&((i<W1)||(i>=W1&&i<B1)||(i>=W2&&i<B2))){decay=settings[2]*p[i];}"+
      "p[i]=p[i]-update-decay;}";
    return s;
  };


  function cpuReferenceStep(initialState, batch, vocabularySize, learningRate, optimizerStep, optimizer) {
    const parameters = new Float32Array(initialState.parameters);
    const firstMoment = new Float32Array(initialState.firstMoment);
    const secondMoment = new Float32Array(initialState.secondMoment);
    const gradients = new Float32Array(PARAMS);
    const input = new Float32Array(INPUT);
    const hidden = new Float32Array(HIDDEN);
    const hiddenDelta = new Float32Array(HIDDEN);
    const embeddingInputGradient = new Float32Array(INPUT);
    const probabilities = new Float32Array(VOCAB);
    const active = [];
    for (let b = 0; b < batch.targets.length; b++) {
      for (let j = 0; j < INPUT; j++) {
        const token = batch.contexts[b * CONTEXT + Math.floor(j / EMBED)];
        input[j] = parameters[token * EMBED + (j % EMBED)];
      }
      active.length = 0;
      for (let k = 0; k < HIDDEN; k++) {
        let sum = parameters[B1 + k];
        const row = W1 + k * INPUT;
        for (let j = 0; j < INPUT; j++) sum += parameters[row + j] * input[j];
        hidden[k] = (sum > 0 ? sum : 0) * batch.dropoutMask[b * HIDDEN + k];
        if (hidden[k] > 0) active.push(k);
      }
      let maximum = -Infinity;
      for (let c = 0; c < vocabularySize; c++) {
        let sum = parameters[B2 + c];
        const row = W2 + c * HIDDEN;
        for (let n = 0; n < active.length; n++) {
          const k = active[n];
          sum += parameters[row + k] * hidden[k];
        }
        probabilities[c] = sum;
        if (sum > maximum) maximum = sum;
      }
      let denominator = 0;
      for (let c = 0; c < vocabularySize; c++) {
        const value = Math.exp(probabilities[c] - maximum);
        probabilities[c] = value;
        denominator += value;
      }
      const inverse = 1 / Math.max(denominator, 1e-20);
      for (let c = 0; c < vocabularySize; c++) probabilities[c] *= inverse;

      hiddenDelta.fill(0);
      const target = batch.targets[b];
      for (let c = 0; c < vocabularySize; c++) {
        const delta = probabilities[c] - (c === target ? 1 : 0);
        gradients[B2 + c] += delta;
        const row = W2 + c * HIDDEN;
        for (let n = 0; n < active.length; n++) {
          const k = active[n];
          gradients[row + k] += delta * hidden[k];
          hiddenDelta[k] += delta * parameters[row + k];
        }
      }
      for (let n = 0; n < active.length; n++) {
        const k = active[n];
        const delta = hiddenDelta[k] * batch.dropoutMask[b * HIDDEN + k];
        if (delta === 0) continue;
        gradients[B1 + k] += delta;
        const row = W1 + k * INPUT;
        for (let j = 0; j < INPUT; j++) gradients[row + j] += delta * input[j];
      }
      embeddingInputGradient.fill(0);
      for (let n = 0; n < active.length; n++) {
        const k = active[n];
        const delta = hiddenDelta[k] * batch.dropoutMask[b * HIDDEN + k];
        if (delta === 0) continue;
        const row = W1 + k * INPUT;
        for (let j = 0; j < INPUT; j++) embeddingInputGradient[j] += delta * parameters[row + j];
      }
      for (let slot = 0; slot < CONTEXT; slot++) {
        const token = batch.contexts[b * CONTEXT + slot];
        const row = token * EMBED;
        const inputStart = slot * EMBED;
        for (let j = 0; j < EMBED; j++) gradients[row + j] += embeddingInputGradient[inputStart + j];
      }
    }

    const ranges = [
      [0, vocabularySize * EMBED],
      [W1, B1],
      [B1, W2],
      [W2, W2 + vocabularySize * HIDDEN],
      [B2, B2 + vocabularySize]
    ];
    let squaredNorm = 0;
    const inverseBatch = 1 / batch.targets.length;
    for (const range of ranges) {
      for (let i = range[0]; i < range[1]; i++) {
        gradients[i] *= inverseBatch;
        squaredNorm += gradients[i] * gradients[i];
      }
    }
    const norm = Math.sqrt(squaredNorm);
    const clip = norm > 5 ? 5 / norm : 1;
    const correction1 = 1 - Math.pow(0.9, optimizerStep);
    const correction2 = 1 - Math.pow(0.999, optimizerStep);
    const sqrtCorrection2 = Math.sqrt(correction2);
    const updateScale = learningRate * sqrtCorrection2 / correction1;
    const scaledEpsilon = 1e-8 * sqrtCorrection2;
    const decay = optimizer === "adamw" ? learningRate * 0.0001 : 0;
    for (const range of ranges) {
      const useWeightDecay = decay !== 0 && (range[0] === 0 || range[0] === W1 || range[0] === W2);
      for (let i = range[0]; i < range[1]; i++) {
        const gradient = gradients[i] * clip;
        const m = 0.9 * firstMoment[i] + 0.1 * gradient;
        const v = 0.999 * secondMoment[i] + 0.001 * gradient * gradient;
        firstMoment[i] = m;
        secondMoment[i] = v;
        const adaptiveUpdate = updateScale * m / (Math.sqrt(v) + scaledEpsilon);
        const weightDecay = useWeightDecay ? decay * parameters[i] : 0;
        parameters[i] -= adaptiveUpdate + weightDecay;
      }
    }
    return {parameters, firstMoment, secondMoment};
  }

  class WebGPUTrainingBackend {
    constructor(options) {
      const o=options||{};
      this.gpu=o.gpu===undefined?(root.navigator&&root.navigator.gpu?root.navigator.gpu:null):o.gpu;
      this.batchSize=Math.max(1,Math.floor(Number(o.batchSize)||32));
      this.vocabularySize=Math.max(4,Math.min(VOCAB,Math.floor(Number(o.vocabularySize)||VOCAB)));
      this.device=null;this.buffers={};this.pipelines={};this.groups={};
      this._status={available:false,backend:"cpu",reason:"not-initialized"};
      this._disposed=false;this._deviceLost=false;this._partialCount=Math.ceil(PARAMS/NORM_WG);
    }
    status(){return Object.assign({},this._status);}
    async initialize(state){
      if(!this.gpu||typeof this.gpu.requestAdapter!=="function"){this._status={available:false,backend:"cpu",reason:"unsupported"};return this.status();}
      if(!state||!(state.parameters instanceof Float32Array)||state.parameters.length!==PARAMS||
        !(state.firstMoment instanceof Float32Array)||state.firstMoment.length!==PARAMS||
        !(state.secondMoment instanceof Float32Array)||state.secondMoment.length!==PARAMS){
        this._status={available:false,backend:"cpu",reason:"invalid-model-state"};return this.status();
      }
      try{
        const adapter=await this.gpu.requestAdapter({powerPreference:"high-performance"});
        if(!adapter){this._status={available:false,backend:"cpu",reason:"no-adapter"};return this.status();}
        const bytes=this.batchSize*PARAMS*4,limits=adapter.limits||{};
        if((limits.maxStorageBufferBindingSize&&bytes>limits.maxStorageBufferBindingSize)||
          (limits.maxBufferSize&&bytes>limits.maxBufferSize)){
          this._status={available:false,backend:"cpu",reason:"buffer-limit",requiredBytes:bytes,
            maxStorageBufferBindingSize:limits.maxStorageBufferBindingSize||null};return this.status();
        }
        this.device=await adapter.requestDevice();
        this.device.lost.then(info=>{
          if(this._disposed)return;this._deviceLost=true;
          this._status={available:false,backend:"cpu",reason:"device-lost",
            message:info&&info.message?info.message:"WebGPU device was lost"};
        }).catch(()=>{});
        this._allocate(state);
        await this._pipelines();
        this._groups();
        this._status={available:true,backend:"webgpu",reason:null,batchSize:this.batchSize,
          vocabularySize:this.vocabularySize,parameterCount:PARAMS,gradientBufferBytes:bytes};
        return this.status();
      }catch(error){
        this._destroyBuffers();if(this.device&&this.device.destroy)this.device.destroy();this.device=null;
        this._status={available:false,backend:"cpu",reason:"initialization-failed",
          message:error&&error.message?error.message:String(error)};return this.status();
      }
    }
    _buffer(name,size,usage){
      const value=this.device.createBuffer({label:"Sherlock "+name,size:(size+3)&~3,usage});
      this.buffers[name]=value;return value;
    }
    _allocate(state){
      const U=root.GPUBufferUsage||{STORAGE:128,COPY_DST:8,COPY_SRC:4,MAP_READ:1};
      const storage=U.STORAGE|U.COPY_DST|U.COPY_SRC,readback=U.MAP_READ|U.COPY_DST,b=this.batchSize;
      this._buffer("parameters",PARAMS*4,storage);this._buffer("firstMoment",PARAMS*4,storage);
      this._buffer("secondMoment",PARAMS*4,storage);this._buffer("contexts",b*CONTEXT*4,storage);
      this._buffer("targets",b*4,storage);this._buffer("dropout",b*HIDDEN*4,storage);
      this._buffer("preacts",b*HIDDEN*4,storage);this._buffer("logits",b*this.vocabularySize*4,storage);
      this._buffer("probabilities",b*this.vocabularySize*4,storage);this._buffer("losses",b*4,storage);
      this._buffer("hiddenDelta",b*HIDDEN*4,storage);this._buffer("inputGradient",b*INPUT*4,storage);
      this._buffer("perExampleGrad",b*PARAMS*4,storage);this._buffer("gradients",PARAMS*4,storage);
      this._buffer("partialSums",this._partialCount*4,storage);this._buffer("clipScale",4,storage);
      this._buffer("settings",16,storage);this._buffer("lossReadback",b*4,readback);
      this._buffer("parametersReadback",PARAMS*4,readback);this._buffer("firstMomentReadback",PARAMS*4,readback);
      this._buffer("secondMomentReadback",PARAMS*4,readback);
      this.device.queue.writeBuffer(this.buffers.parameters,0,state.parameters);
      this.device.queue.writeBuffer(this.buffers.firstMoment,0,state.firstMoment);
      this.device.queue.writeBuffer(this.buffers.secondMoment,0,state.secondMoment);
    }
    async _pipelines(){
      this.device.pushErrorScope("validation");
      const shaders=shadersFor(this.batchSize,this.vocabularySize);
      for(const name of Object.keys(shaders)){
        const module=this.device.createShaderModule({label:"Sherlock "+name,code:shaders[name]});
        if(module&&typeof module.getCompilationInfo==="function"){
          const info=await module.getCompilationInfo(),errors=(info.messages||[]).filter(x=>x.type==="error");
          if(errors.length)throw new Error(name+" WGSL compilation failed: "+errors.map(x=>x.message).join("; "));
        }
        this.pipelines[name]=this.device.createComputePipeline({label:"Sherlock "+name,layout:"auto",
          compute:{module,entryPoint:"main"}});
      }
      const error=await this.device.popErrorScope();if(error)throw new Error(error.message||"WebGPU pipeline validation failed.");
    }
    _bind(name,names){
      this.groups[name]=this.device.createBindGroup({label:"Sherlock "+name+" bindings",
        layout:this.pipelines[name].getBindGroupLayout(0),
        entries:names.map((key,binding)=>({binding,resource:{buffer:this.buffers[key]}}))});
    }
    _groups(){
      this._bind("forwardHidden",["parameters","contexts","preacts"]);
      this._bind("forwardOutput",["parameters","preacts","dropout","logits"]);
      this._bind("softmax",["logits","targets","probabilities","losses"]);
      this._bind("hiddenDelta",["parameters","probabilities","targets","preacts","dropout","hiddenDelta"]);
      this._bind("inputGradient",["parameters","hiddenDelta","inputGradient"]);
      this._bind("gradEmbedding",["contexts","inputGradient","perExampleGrad"]);
      this._bind("gradW1",["parameters","contexts","hiddenDelta","perExampleGrad"]);
      this._bind("gradW2",["preacts","dropout","probabilities","targets","perExampleGrad"]);
      this._bind("reduceGradient",["perExampleGrad","gradients"]);
      this._bind("normPartials",["gradients","partialSums"]);
      this._bind("normFinalize",["partialSums","clipScale"]);
      this._bind("optimizer",["parameters","firstMoment","secondMoment","gradients","clipScale","settings"]);
    }
    _dispatch(pass,name,count){pass.setPipeline(this.pipelines[name]);pass.setBindGroup(0,this.groups[name]);pass.dispatchWorkgroups(Math.max(1,count));}
    async trainBatch(batch){
      if(!this._status.available||!this.device||this._deviceLost)throw new Error("WebGPU training backend is unavailable.");
      if(!batch||!(batch.contexts instanceof Uint32Array)||batch.contexts.length!==this.batchSize*CONTEXT||
        !(batch.targets instanceof Uint32Array)||batch.targets.length!==this.batchSize||
        !(batch.dropoutMask instanceof Float32Array)||batch.dropoutMask.length!==this.batchSize*HIDDEN)
        throw new Error("WebGPU batch shape does not match the configured batch size.");
      for(let i=0;i<batch.targets.length;i++)if(batch.targets[i]>=this.vocabularySize)throw new Error("WebGPU target is outside the active vocabulary.");
      for(let i=0;i<batch.contexts.length;i++)if(batch.contexts[i]>=this.vocabularySize)throw new Error("WebGPU context token is outside the active vocabulary.");
      const lr=Number(batch.learningRate),step=Math.floor(Number(batch.optimizerStep));
      if(!Number.isFinite(lr)||lr<=0||!Number.isSafeInteger(step)||step<1)throw new Error("WebGPU optimizer settings are invalid.");
      const c1=1-Math.pow(0.9,step),c2=1-Math.pow(0.999,step),sqrtC2=Math.sqrt(c2);
      this.device.queue.writeBuffer(this.buffers.contexts,0,batch.contexts);
      this.device.queue.writeBuffer(this.buffers.targets,0,batch.targets);
      this.device.queue.writeBuffer(this.buffers.dropout,0,batch.dropoutMask);
      this.device.queue.writeBuffer(this.buffers.settings,0,new Float32Array([
        lr*sqrtC2/c1,1e-8*sqrtC2,batch.optimizer==="adamw"?lr*0.0001:0,lr
      ]));
      const encoder=this.device.createCommandEncoder({label:"Sherlock WebGPU training batch"});
      const pass=encoder.beginComputePass({label:"Sherlock WebGPU forward/backward/AdamW"});
      this._dispatch(pass,"forwardHidden",Math.ceil(this.batchSize*HIDDEN/WG));
      this._dispatch(pass,"forwardOutput",Math.ceil(this.batchSize*this.vocabularySize/WG));
      this._dispatch(pass,"softmax",this.batchSize);
      this._dispatch(pass,"hiddenDelta",Math.ceil(this.batchSize*HIDDEN/WG));
      this._dispatch(pass,"inputGradient",Math.ceil(this.batchSize*INPUT/WG));
      this._dispatch(pass,"gradEmbedding",Math.ceil(this.batchSize*this.vocabularySize*EMBED/WG));
      this._dispatch(pass,"gradW1",Math.ceil(this.batchSize*(W2-W1)/WG));
      this._dispatch(pass,"gradW2",Math.ceil(this.batchSize*(PARAMS-W2)/WG));
      this._dispatch(pass,"reduceGradient",Math.ceil(PARAMS/WG));
      this._dispatch(pass,"normPartials",Math.ceil(PARAMS/NORM_WG));
      this._dispatch(pass,"normFinalize",1);
      this._dispatch(pass,"optimizer",Math.ceil(PARAMS/WG));
      pass.end();encoder.copyBufferToBuffer(this.buffers.losses,0,this.buffers.lossReadback,0,this.batchSize*4);
      this.device.queue.submit([encoder.finish()]);
      try {
        await this.buffers.lossReadback.mapAsync((root.GPUMapMode||{READ:1}).READ);
        const losses=new Float32Array(this.buffers.lossReadback.getMappedRange().slice(0));
        this.buffers.lossReadback.unmap();
        let loss=0;for(let i=0;i<losses.length;i++)loss+=losses[i];
        return {loss:loss/losses.length,backend:"webgpu",committed:true};
      } catch (error) {
        if (this._deviceLost) throw error;
        // The optimizer dispatch was already submitted. A loss-only readback
        // failure must not make the worker replay or miscount a committed step.
        return {loss:null,backend:"webgpu",committed:true,
          lossReadbackError:error&&error.message?error.message:String(error)};
      }
    }
    async _read(source,target){
      const encoder=this.device.createCommandEncoder({label:"Sherlock checkpoint readback"});
      encoder.copyBufferToBuffer(this.buffers[source],0,this.buffers[target],0,PARAMS*4);
      this.device.queue.submit([encoder.finish()]);
      const buffer=this.buffers[target];await buffer.mapAsync((root.GPUMapMode||{READ:1}).READ);
      const value=new Float32Array(buffer.getMappedRange().slice(0));buffer.unmap();return value;
    }
    async verifyParity(options) {
      if (!this._status.available) return {passed: false, reason: "backend-unavailable"};
      const settings = options || {};
      const learningRate = Number(settings.learningRate);
      const optimizerStep = Math.floor(Number(settings.optimizerStep));
      const optimizer = settings.optimizer === "adamw" ? "adamw" : "adam";
      if (!Number.isFinite(learningRate) || learningRate <= 0 || !Number.isSafeInteger(optimizerStep) || optimizerStep < 1)
        return {passed: false, reason: "invalid-parity-settings"};
      const initial = await this.readState();
      const contexts = new Uint32Array(this.batchSize * CONTEXT);
      const targets = new Uint32Array(this.batchSize);
      const dropoutMask = new Float32Array(this.batchSize * HIDDEN);
      const tokenSpan = Math.min(this.vocabularySize, 4);
      for (let b = 0; b < this.batchSize; b++) {
        targets[b] = (b + 1) % tokenSpan;
        for (let slot = 0; slot < CONTEXT; slot++) contexts[b * CONTEXT + slot] = (b * 3 + slot * 2) % tokenSpan;
        for (let k = 0; k < HIDDEN; k++) dropoutMask[b * HIDDEN + k] = k % 5 === 0 ? 0 : 1 / 0.85;
      }
      const batch = {contexts, targets, dropoutMask};
      const expected = cpuReferenceStep(initial, batch, this.vocabularySize, learningRate, optimizerStep, optimizer);
      let actual = null;
      try {
        await this.trainBatch(Object.assign({}, batch, {learningRate, optimizerStep, optimizer}));
        actual = await this.readState();
      } finally {
        if (this.device && !this._deviceLost) {
          this.device.queue.writeBuffer(this.buffers.parameters, 0, initial.parameters);
          this.device.queue.writeBuffer(this.buffers.firstMoment, 0, initial.firstMoment);
          this.device.queue.writeBuffer(this.buffers.secondMoment, 0, initial.secondMoment);
        }
      }
      if (!actual) return {passed: false, reason: "parity-readback-failed"};
      let maxParameterError = 0;
      let maxMomentError = 0;
      for (let i = 0; i < PARAMS; i++) {
        maxParameterError = Math.max(maxParameterError, Math.abs(actual.parameters[i] - expected.parameters[i]));
        maxMomentError = Math.max(maxMomentError, Math.abs(actual.firstMoment[i] - expected.firstMoment[i]),
          Math.abs(actual.secondMoment[i] - expected.secondMoment[i]));
      }
      const tolerance = Number.isFinite(Number(settings.tolerance)) ? Number(settings.tolerance) : 0.0001;
      const passed = maxParameterError <= tolerance && maxMomentError <= tolerance;
      this._status.parityVerified = passed;
      this._status.maxParameterError = maxParameterError;
      this._status.maxMomentError = maxMomentError;
      return {passed, reason: passed ? null : "numeric-parity-failed", maxParameterError, maxMomentError, tolerance};
    }
    async readState(){
      if(!this._status.available||!this.device||this._deviceLost)throw new Error("Cannot read state after WebGPU device loss.");
      const values=await Promise.all([
        this._read("parameters","parametersReadback"),
        this._read("firstMoment","firstMomentReadback"),
        this._read("secondMoment","secondMomentReadback")
      ]);
      return {parameters:values[0],firstMoment:values[1],secondMoment:values[2]};
    }
    async dispose(){
      this._disposed=true;this._destroyBuffers();
      if(this.device&&this.device.destroy)this.device.destroy();
      this.device=null;this._status={available:false,backend:"cpu",reason:"disposed"};
    }
    _destroyBuffers(){for(const buffer of Object.values(this.buffers)){try{buffer.destroy();}catch(_){}}this.buffers={};}
  }
  root.SherlockWebGPUTrainingBackend={WebGPUTrainingBackend,constants:{VOCAB,CONTEXT,EMBED,INPUT,HIDDEN,W1_OFFSET:W1,B1_OFFSET:B1,W2_OFFSET:W2,B2_OFFSET:B2,PARAMS}};
})(typeof self!=="undefined"?self:globalThis);
