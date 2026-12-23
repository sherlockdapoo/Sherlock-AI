"use strict";
const test=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const vm=require("node:vm");
const root=path.resolve(__dirname,"..");
const html=fs.readFileSync(path.join(root,"index.html"),"utf8");
const css=fs.readFileSync(path.join(root,"workspace.css"),"utf8");
const playground=fs.readFileSync(path.join(root,"playground","index.html"),"utf8");
const playgroundCss=fs.readFileSync(path.join(root,"playground","workspace.css"),"utf8");
const runtimeValidator=fs.readFileSync(path.join(root,"scripts","validate_conversation_runtime.py"),"utf8");
const workspaceWorkflow=fs.readFileSync(path.join(root,".github","workflows","validate-workspace.yml"),"utf8");

test("research workspace has a distinct, structured information architecture",()=>{
 for(const id of ["cloudTelemetry","cloudOperations","cloudDiagnostics","cloudPlayground","playgroundPanel"])assert.ok(html.includes('id="'+id+'"'),"missing section "+id);
 for(const label of ["DATASET REVISION","MODEL COMPATIBILITY","TRAIN / VALIDATION","CHECKPOINT REPOSITORY"])assert.ok(html.includes(label));
 assert.ok(html.includes("sherlock-public-conversation-v2.1-2026-12"));
 assert.ok(html.includes("sherlock-conversation-corpus-v2.1-model-2026-12"));
 assert.ok(html.includes("Training runtime"));
 assert.ok(html.includes("Weight decay"));
 assert.ok(html.includes("0.0001"));
 assert.ok(html.includes("resetSavedModelBtn"));
 assert.ok(html.includes("private Hugging Face cloud checkpoints"));
 assert.match(html,/<section class="stats" aria-label="Legacy local model metrics" hidden>/);
 assert.ok(html.includes("v0.27.12"));
 assert.ok(html.includes('<link rel="stylesheet" href="workspace.css?v=0.27.12">'));
 assert.match(fs.readFileSync(path.join(root,"human.css"),"utf8"),/--workspace-paper:#f5f4ef/);
 assert.ok(fs.readFileSync(path.join(root,"human.css"),"utf8").includes("@media (orientation:landscape) and (min-height:500px)"));
 assert.match(css,/grid-template-columns:208px minmax\(0,1fr\)/);
 assert.match(css,/background:linear-gradient\(145deg,#eaf1eb,#dce8df\)!important/);
 assert.match(css,/color:#174d46!important/);
});

test("cloud telemetry controls and existing graph bindings remain present",()=>{
 for(const id of ["cloudLossChart","cloudSpeedChart","cloudSteps","cloudSpeed","cloudTrainLoss","cloudValLoss","cloudAccuracy","cloudBestAccuracy","cloudStartAction","cloudStopAction","cloudWeightStatus","cloudWeightHash","cloudReportHistory","cloudRuntimeProfile","cloudPlaygroundFrame"])assert.ok(html.includes('id="'+id+'"'),"missing binding "+id);
 assert.ok(html.includes("/api/training/metrics"));
 assert.ok(html.includes("document.history"));
 assert.doesNotMatch(html,/SUPABASE|Supabase|supabase/);
 assert.ok(css.includes("v0.27.1"));
 assert.match(html,/canvas\.onpointermove/);
 assert.equal((html.match(/class="cloud-chart-tooltip"/g)||[]).length,3);
 assert.ok(html.includes("tooltip.textContent"));
 assert.ok(html.includes('event.pointerType!=="touch"'));
 assert.match(html,/options\.steps\?\.length/);
 assert.match(html,/Update 1 → /);
 assert.ok(html.includes('id="cloudAccuracyChart"'));
 assert.ok(html.includes('id="cloudAccuracyRange"'));
 assert.ok(html.includes("fixedMin:0,fixedMax:100"));
 assert.ok(html.includes("Number(row.accuracy)"));
 assert.ok(html.includes("No validation accuracy samples have been published yet"));
});

test("full cloud metric history remains intact and chart decimation preserves endpoints",()=>{
 assert.match(html,/const sample=history\.length>900\?history\.filter\(\(_,i\)=>i===0\|\|i===history\.length-1/);
 assert.match(html,/set\("cloudLossRange","Update 1 → "\+\(history\.at\(-1\)\?\.steps\|\|"live"\)\)/);
 assert.match(html,/history\.length>2500|slice\(-2500\)|MAX_CLOUD_HISTORY/);
});

test("Playground is versioned and retains its device-local inference contract",()=>{
 assert.ok(playground.includes("<title>Sherlock AI · Playground 1.45</title>"));
 assert.ok(playground.includes("PLAYGROUND 1.45"));
 assert.ok(playground.includes("Saved on this device"));
 assert.ok(playground.includes("findSavedCheckpoint"));
 assert.ok(playground.includes("Retry requested. Checking this browser"));
 assert.ok(playground.includes("retryButton.setAttribute('aria-busy','true')"));
 assert.ok(playground.includes("private Hugging Face cloud checkpoints"));
 assert.ok(playgroundCss.includes(".trace-box{"));
 assert.ok(playgroundCss.includes(".playground-workspace{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr)"));
 assert.ok(playground.includes('circle cx="17" cy="16" r="10.5"'));
 assert.ok(playground.includes("Device storage only"));
 assert.doesNotMatch(playground,/SUPABASE|Supabase|supabase|fetchCloudCheckpoint|playground-model-checkpoint/);
 assert.match(playground,/<link rel="stylesheet" href="workspace\.css\?v=1\.45">/);
 assert.ok(playgroundCss.includes("--paper:#f5f4ef"));
 assert.ok(runtimeValidator.includes("<title>Sherlock AI · Playground 1.45</title>"));
 assert.ok(runtimeValidator.includes("PLAYGROUND 1.45"));
 assert.ok(playground.includes("playground-hero"));
  assert.ok(playground.includes("id=\"generationInspector\""));
  assert.ok(playground.includes("sherlock-playground-height"));
  assert.ok(html.includes("sherlock-playground-height"));
});

test("all active workspace panels use the same light palette and accessible disabled controls",()=>{
 assert.match(fs.readFileSync(path.join(root,"human.css"),"utf8"),/color-scheme:light/);
 assert.match(css,/#settingsPanel \.settings-item\{background:var\(--workspace-surface\)!important/);
 assert.match(css,/#settingsPanel input,#settingsPanel select,#settingsPanel textarea/);
 assert.match(css,/#cloudPanel button:disabled/);
 assert.match(fs.readFileSync(path.join(root,"human.css"),"utf8"),/--workspace-danger:#8a443b/);
 assert.ok(html.includes('<link rel="stylesheet" href="workspace.css?v=0.27.12">'));
});
test("left navigation stays vertical on tablet and mobile drawer widths",()=>{
 assert.match(css,/@media\(max-width:980px\)\{[\s\S]*?\.sidebar \.tabs\{[^}]*flex-direction:column/s);
 assert.match(css,/@media\(max-width:900px\)\{[\s\S]*?\.sidebar\{position:fixed/s);
});

test("legacy embedded dark tokens are overridden by one authoritative light palette",()=>{
 assert.match(fs.readFileSync(path.join(root,"human.css"),"utf8"),/--bg:#f5f4ef/);
 assert.match(fs.readFileSync(path.join(root,"human.css"),"utf8"),/--text:#252e2a/);
 assert.match(css,/body :is\(\.card,\.stat,\.visual-card/);
 assert.match(css,/body :is\(\.field,input,select,textarea\)/);
 assert.match(css,/body :is\(\.btn-secondary,\.tab,\.cloud-action:not\(\.primary\)/);
 assert.ok(html.includes('<link rel="stylesheet" href="workspace.css?v=0.27.12">'));
});

test("human workspace refinement is loaded after legacy styles and keeps the existing layout responsive",()=>{
 const human=fs.readFileSync(path.join(root,"human.css"),"utf8");
 assert.ok(html.includes('<link rel="stylesheet" href="human.css?v=0.27.12">'));
 assert.ok(html.indexOf('workspace.css?v=0.27.12')<html.indexOf('human.css?v=0.27.12'));
 assert.ok(html.includes('Website version 0.27.12'));
 assert.match(human,/--human-bg:#f5f4ef/);
 assert.match(human,/--bg:#f5f4ef/);
 assert.match(human,/--workspace-paper:#f5f4ef/);
 assert.equal((html.match(/:root/g)||[]).length,0,"legacy inline styles must not redefine the palette");
 assert.equal((css.match(/:root/g)||[]).length,0,"workspace.css must not redefine the palette");
 assert.equal((human.match(/:root/g)||[]).length,1,"human.css must be the sole theme token source");
 const cssSources=[html,css,human].join("\n");
 const referenced=new Set([...cssSources.matchAll(/var\(\s*(--[\w-]+)/g)].map(match=>match[1]));
 const defined=new Set([...human.matchAll(/(--[\w-]+)\s*:/g)].map(match=>match[1]));
 for(const token of referenced)assert.ok(defined.has(token),"undefined theme token: "+token);
 assert.match(workspaceWorkflow,/pull_request:[\s\S]*?human\.css/);
 assert.match(human, /\.stats\[hidden\]\{display:none!important\}/);
 assert.match(human,/\.workspace-shell\{grid-template-columns:216px minmax\(0,1fr\)/);
 assert.match(human,/\.cloud-hero\{[\s\S]*?background:#eaf1e9/);
 assert.match(human,/@media\(min-width:681px\)[\s\S]*?\.workspace-shell\{display:grid!important/s);
 assert.match(human,/prefers-reduced-motion:reduce/);
 assert.match(human,/focus-visible/);
 assert.match(html,/const benchmarkStatus = \$\('gsm8kBenchmarkStatus'\);[\s\S]*?if \(!benchmarkStatus \|\| !benchmarkButton\) return;/);
 assert.ok(html.includes('Track training progress, review results and check that your saved model is healthy.'));
});

test("workspace markup has unique IDs and no broken tab-panel labels",()=>{
 const ids=[...html.matchAll(/\bid=["']([^"']+)["']/g)].map(match=>match[1]);
 assert.equal(new Set(ids).size,ids.length,"duplicate element IDs make selectors and ARIA references ambiguous");
 const idSet=new Set(ids);
 for(const match of html.matchAll(/aria-labelledby=["']([^"']+)["']/g)){
  for(const id of match[1].split(/\s+/))assert.ok(idSet.has(id),"missing aria-labelledby target: "+id);
 }
 assert.equal(html.includes("\\n<link rel=\"stylesheet\""),false,"stylesheet tags must be separated by a real newline, not literal backslash-n text");
});


test("all inline classic scripts in the website and Playground parse successfully",()=>{
 const documents=[["index.html",html],["playground/index.html",playground]];
 for(const [filename,source] of documents){
  const scripts=[...source.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)];
  for(let index=0;index<scripts.length;index++){
   const attributes=scripts[index][1];
   if(/\bsrc\s*=/.test(attributes)||/type\s*=\s*["'](?:module|application\/json|application\/ld\+json)["']/i.test(attributes))continue;
   new vm.Script(scripts[index][2],{filename:filename+":inline-"+(index+1)});
  }
 }
});

test("website and Playground local asset and ARIA references resolve",()=>{
 const documents=[["index.html",html],["playground/index.html",playground]];
 for(const [filename,source] of documents){
  const ids=new Set([...source.matchAll(/\bid=["']([^"']+)["']/g)].map(match=>match[1]));
  for(const attribute of ["aria-labelledby","aria-controls"]){
   for(const match of source.matchAll(new RegExp(attribute+"=[\\\"']([^\\\"']+)[\\\"']","g"))){
    for(const id of match[1].split(/\s+/))assert.ok(ids.has(id),filename+" has missing "+attribute+" target: "+id);
   }
  }
  for(const match of source.matchAll(/(?:src|href)=["']([^"']+)["']/gi)){
   const url=match[1];
   if(!url||/^(https?:|data:|mailto:|tel:|#|javascript:)/i.test(url))continue;
   const local=url.split(/[?#]/)[0];
   if(!local)continue;
   let target=path.resolve(root,path.dirname(filename),local);
   if(local.endsWith("/"))target=path.join(target,"index.html");
   assert.ok(fs.existsSync(target),filename+" references missing local asset: "+url);
  }
 }
});


test("retired Neural Lab and benchmark DOM references are guarded",()=>{
 const referenced=[...html.matchAll(/\$\(\s*["']([^"']+)["']\s*\)/g)].map(match=>match[1]);
 const ids=new Set([...html.matchAll(/\bid=["']([^"']+)["']/g)].map(match=>match[1]));
 const missing=[...new Set(referenced.filter(id=>!ids.has(id)))].sort();
 const expected=[
  "benchmarkFrame","gsm8kBenchmarkAccuracy","gsm8kBenchmarkBtn","gsm8kBenchmarkComparison",
  "gsm8kBenchmarkHistory","gsm8kBenchmarkLoss","gsm8kBenchmarkSamples","gsm8kBenchmarkStatus",
  "networkCanvas","networkConnectionCount","networkMaxActivation","networkTopCharacter","networkVisualStatus"
 ].sort();
 assert.deepEqual(missing,expected);
 assert.match(html,/if \(!benchmarkFrame\) return;/);
 assert.match(html,/const canvas = \$\('networkCanvas'\);\s*if \(!canvas\) return;/);
 assert.match(html,/const benchmarkStatus = \$\('gsm8kBenchmarkStatus'\);\s*const benchmarkButton = \$\('gsm8kBenchmarkBtn'\);\s*if \(!benchmarkStatus \|\| !benchmarkButton\) return;/);
 assert.match(html,/const accuracy = \$\('gsm8kBenchmarkAccuracy'\);\s*if \(!accuracy\) return;/);
});


test("v0.27.12 removes the drawer backdrop from the desktop grid so content stays beside navigation",()=>{
 const human=fs.readFileSync(path.join(root,"human.css"),"utf8");
 assert.match(human,/\.workspace-shell > \.nav-backdrop\s*\{\s*display:none!important/);
 assert.ok(html.includes("Website version 0.27.12"));
});

test("v0.27.12 final polish keeps the dashboard readable and mobile navigation reachable",()=>{
 const human=fs.readFileSync(path.join(root,"human.css"),"utf8");
 assert.ok(html.includes('Website version 0.27.12'));
 assert.ok(html.includes('human.css?v=0.27.12'));
 assert.match(human,/\.topbar>\.status\{display:none!important\}/);
 assert.match(human,/@media\(max-width:900px\)[\s\S]*?\.nav-toggle\{display:inline-flex!important/s);
 assert.match(human,/@media\(max-width:560px\)[\s\S]*?\.cloud-control-grid\{grid-template-columns:repeat\(2,minmax\(0,1fr\)\)!important\}/s);
 assert.match(human,/env\(safe-area-inset-bottom\)/);
 assert.match(human,/prefers-reduced-motion:reduce/);
});

test("v0.27.12 removes legacy navy surfaces and uses the shared paper palette",()=>{
 const human=fs.readFileSync(path.join(root,"human.css"),"utf8");
 assert.ok(human.includes("body .visual-caution{background:#edf3ed!important"));
 assert.ok(human.includes(".settings-item>strong{font:650 13px/1.45 system-ui"));
 assert.ok(human.includes("@media(max-width:480px){.settings-grid{grid-template-columns:minmax(0,1fr)!important}"));
 assert.ok(playgroundCss.includes("html,body{margin:0;min-height:100%;background:var(--paper)"));
 assert.ok(playgroundCss.includes(".work-card{min-width:0;border:1px solid var(--line)"));
 assert.ok(css.includes(".cloud-playground-embed iframe{background:#f7f8f4!important"));
 assert.ok(playground.includes('theme-color" content="#f1f2ed"'));
 assert.ok(playground.includes("workspace.css?v=1.45"));
});
test("switching workspace tabs resets the previous panel scroll offset",()=>{
 assert.ok(html.includes("window.scrollTo({ top: 0, left: 0, behavior: 'auto' })"));
});



test("v0.27.13 uses a flex workspace row so the navigation backdrop cannot create an implicit grid row", () => {
  const css = fs.readFileSync(path.join(root, "human.css"), "utf8");
  assert.match(css, /display:flex!important;\s*flex-flow:row nowrap!important/);
  assert.match(css, /workspace-shell > \.nav-backdrop[\s\S]*?display:none!important/);
  assert.match(css, /workspace-shell > \.workspace-content[\s\S]*?flex:1 1 0!important/);
  assert.ok(html.includes("Website version 0.27.13"));
});
