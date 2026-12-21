"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const {buildModelRoster, mergeModels, runTrainingRound, validateCatalog} = require("../scripts/v3/multi-model-training-engine.cjs");

function catalog() {
  return {schema:"sherlock-v3-category-catalog",schemaVersion:1,
    modelCompatibilityId:"test-model-v1",tokenizerFingerprint:"test-tokenizer",
    baseCheckpointRef:"hf://private/base@immutable",
    categories:{
      mathematics:{name:"Mathematics",status:"ready",datasetRevision:"math-r1",
        train:{datasetId:"math",revision:"math-r1",split:"train",uri:"hf://math/train"},
        validation:{datasetId:"math",revision:"math-r1",split:"validation",uri:"hf://math/validation"}},
      conversation:{name:"Conversation",status:"ready",datasetRevision:"chat-r1",
        train:{datasetId:"chat",revision:"chat-r1",split:"train",uri:"hf://chat/train"},
        validation:{datasetId:"chat",revision:"chat-r1",split:"validation",uri:"hf://chat/validation"}},
      science:{name:"Science",status:"candidate",datasetRevision:"science-r1"}
    }};
}
function adapter(spec, metrics, calls) {
  return {
    async train(args){calls.push({event:"train",id:spec.modelId,category:args.categoryId,uri:args.dataset.uri});return {steps:args.maxSteps};},
    async evaluate(args){calls.push({event:"eval",id:spec.modelId,category:args.categoryId,uri:args.dataset.uri});return metrics[spec.modelId]||{loss:1,accuracy:.5,examples:10};},
    async saveCheckpoint(){calls.push({event:"save",id:spec.modelId});return {uri:"hf://private/"+spec.modelId,sha256:"a".repeat(64),modelCompatibilityId:spec.modelCompatibilityId,tokenizerFingerprint:spec.tokenizerFingerprint};}
  };
}
test("default roster creates four copies per ready category and skips candidates",()=>{
  const r=buildModelRoster(catalog());assert.equal(r.length,8);
  assert.equal(r.filter(x=>x.categoryId==="mathematics").length,4);
  assert.equal(r.filter(x=>x.categoryId==="conversation").length,4);
  assert.equal(r.some(x=>x.categoryId==="science"),false);
  assert.equal(new Set(r.map(x=>x.seed)).size,8);
  assert.ok(r.every(x=>x.baseCheckpointRef==="hf://private/base@immutable"));
});
test("eight-copy expansion preserves category isolation",()=>{
  const r=buildModelRoster(catalog(),{modelsPerCategory:8,round:2});
  assert.equal(r.length,16);assert.equal(r.filter(x=>x.categoryId==="mathematics").length,8);
  assert.equal(r.filter(x=>x.categoryId==="conversation").length,8);
});
test("unsupported model count and aliased train/validation fail closed",()=>{
  assert.throws(()=>buildModelRoster(catalog(),{modelsPerCategory:6}),/must be 4 or 8/);
  const c=catalog();c.categories.mathematics.validation={...c.categories.mathematics.train};
  assert.throws(()=>validateCatalog(c),/must be distinct/);
});
test("each copy trains and validates only inside its own category; best is selected per category",async()=>{
  const calls=[],metrics={
    "mathematics-r1-m01":{loss:.8,accuracy:.7,examples:20},
    "mathematics-r1-m02":{loss:.6,accuracy:.8,examples:20},
    "mathematics-r1-m03":{loss:.7,accuracy:.9,examples:20},
    "mathematics-r1-m04":{loss:.6,accuracy:.75,examples:20},
    "conversation-r1-m01":{loss:1.1,accuracy:.4,examples:20},
    "conversation-r1-m02":{loss:.9,accuracy:.5,examples:20},
    "conversation-r1-m03":{loss:1,accuracy:.6,examples:20},
    "conversation-r1-m04":{loss:.9,accuracy:.55,examples:20}
  };
  const r=await runTrainingRound({catalog:catalog(),maxSteps:500,maxParallelModels:1,createModel:async s=>adapter(s,metrics,calls)});
  assert.equal(r.totalModels,8);assert.equal(r.modelsPerCategory,4);
  assert.equal(r.mergeStatus,"disabled-pending-explicit-user-approval");
  assert.equal(r.bestByCategory.mathematics.modelId,"mathematics-r1-m02");
  assert.equal(r.bestByCategory.conversation.modelId,"conversation-r1-m04");
  for(const c of calls.filter(x=>x.event==="train"||x.event==="eval")){
    if(c.category==="mathematics")assert.match(c.uri,/math\//);
    if(c.category==="conversation")assert.match(c.uri,/chat\//);
  }
  assert.equal(calls.filter(x=>x.event==="save").length,8);
});
test("invalid metrics and mismatched checkpoint compatibility are rejected",async()=>{
  await assert.rejects(runTrainingRound({catalog:catalog(),createModel:async s=>({
    async train(){return {steps:1};},async evaluate(){return {loss:NaN,accuracy:.5,examples:2};},
    async saveCheckpoint(){return {uri:"hf://x",sha256:"a".repeat(64),modelCompatibilityId:s.modelCompatibilityId,tokenizerFingerprint:s.tokenizerFingerprint};}
  })}),/invalid validation loss/);
  await assert.rejects(runTrainingRound({catalog:catalog(),createModel:async s=>({
    async train(){return {steps:1};},async evaluate(){return {loss:1,accuracy:.5,examples:2};},
    async saveCheckpoint(){return {uri:"hf://x",sha256:"a".repeat(64),modelCompatibilityId:"wrong",tokenizerFingerprint:s.tokenizerFingerprint};}
  })}),/compatibility does not match/);
});
test("merge operation cannot run in this phase",()=>assert.throws(()=>mergeModels(),/Merging is disabled/));
