const test=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const root=path.join(__dirname,"..");
const html=fs.readFileSync(path.join(root,"index.html"),"utf8");
const workflow=fs.readFileSync(path.join(root,".github","workflows","sherlock-v3-corpus-build.yml"),"utf8");
const builder=fs.readFileSync(path.join(root,"scripts","v3","build_v3_category_corpus.py"),"utf8");

test("V3 is a separate workspace tab and panel",()=>{
 assert.match(html,/id="v3Tab"[^>]*data-tab="v3"[^>]*aria-controls="v3Panel"/);
 assert.match(html,/id="v3Panel"[^>]*aria-labelledby="v3Tab"/);
 assert.match(html,/v3: \['v3Tab', 'v3Panel'\]/);
 assert.match(html,/V2\.1 training and checkpoints remain separate/);
});

test("V3 model split is six isolated groups of four independent copies",()=>{
 for(const category of ["Conversation","Mathematics","Science","Commonsense","Logical reasoning","Coding"])
  assert.ok(html.includes(category));
 assert.equal((html.match(/<i>M0[1-4]<\\/i>/g)||[]).length,24);
 assert.match(html,/24 PLANNED MODELS/);
 assert.match(html,/merging is disabled until you explicitly request it/i);
});
test("V3 corpus counter exposes all six categories and refuses estimated counts",()=>{
 for(const id of ["Conversation","Mathematics","Science","Commonsense","Logic","Coding"])
  assert.ok(html.includes('id="v3Count'+id+'"'));
 assert.ok(html.includes('id="v3CountTotal"'));
 assert.match(html,/manifest\.json/);
 assert.match(html,/not substitute V2\.1 counts or guessed totals/);
});

test("V3 corpus build is an independent manual workflow with artifact output",()=>{
 assert.match(workflow,/workflow_dispatch:/);
 assert.match(workflow,/confirm_build/);
 assert.match(workflow,/build_v3_category_corpus\.py/);
 assert.match(workflow,/validate_v3_category_corpus\.py/);
 assert.match(workflow,/sherlock-v3-category-corpus/);
 assert.doesNotMatch(workflow,/sherlock-cpu-cloud-training\.yml/);
});

test("APPS is pinned and merged into the coding category with MIT provenance",()=>{
 assert.match(builder,/"apps": \("codeparrot\/apps", "[a-f0-9]{40}", "MIT"\)/);
 assert.match(builder,/def build_coding\(writer\):[\s\S]*?SOURCES\["apps"\]/);
 assert.match(builder,/"upstream_revision": revision, "upstream_split": "train"/);
});
