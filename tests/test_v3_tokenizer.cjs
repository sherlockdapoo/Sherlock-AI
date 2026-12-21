"use strict";
const test=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const os=require("node:os");
const path=require("node:path");
const {buildTokenizer,walkTokens,STABLE_VOCABULARY}=require("../scripts/v3/build_v3_tokenizer.cjs");

test("V3 tokenizer preserves legacy special and stable token IDs",()=>{
  const tokens=[];
  walkTokens("User: Hi\nSherlock: Hello!",token=>tokens.push(token));
  assert.ok(tokens.includes("\n\n"));
  assert.equal(STABLE_VOCABULARY[0],":");
});

test("shared tokenizer is deterministic and reads training shards only",()=>{
  const root=fs.mkdtempSync(path.join(os.tmpdir(),"sherlock-v3-tokenizer-"));
  try{
    fs.mkdirSync(path.join(root,"math"));
    fs.mkdirSync(path.join(root,"conversation"));
    fs.writeFileSync(path.join(root,"math","train-0001.txt"),"user: explain quokka science\nsherlock: quokka is an example\n\n");
    fs.writeFileSync(path.join(root,"math","validation-0001.txt"),"user: validationonlytoken\nsherlock: held out\n\n");
    fs.writeFileSync(path.join(root,"math","test-0001.txt"),"user: testonlytoken\nsherlock: held out\n\n");
    fs.writeFileSync(path.join(root,"conversation","train-0001.txt"),"user: how are you\nsherlock: doing well\n\n");
    const a=buildTokenizer(root),b=buildTokenizer(root);
    assert.equal(a.tokenizerFingerprint,b.tokenizerFingerprint);
    assert.equal(a.vocabulary[0],"<unk>");
    assert.equal(a.vocabulary[1]," ");
    assert.equal(a.vocabulary[2],"\n\n");
    assert.equal(a.vocabulary[3],"\uE000");
    assert.ok(a.vocabulary.includes("quokka"));
    assert.equal(a.vocabulary.includes("validationonlytoken"),false);
    assert.equal(a.vocabulary.includes("testonlytoken"),false);
    assert.equal(a.sourceHashes.length,2);
  }finally{fs.rmSync(root,{recursive:true,force:true});}
});
