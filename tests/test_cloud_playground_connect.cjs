"use strict";
const test=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const root=path.resolve(__dirname,"..");
const main=fs.readFileSync(path.join(root,"index.html"),"utf8");
const playground=fs.readFileSync(path.join(root,"playground/index.html"),"utf8");

test("cloud throughput graph redraws after the cloud tab becomes visible",()=>{
 assert.match(main,/sherlock-cloud-tab-open/);
 assert.match(main,/ResizeObserver/);
 assert.match(main,/fetchMetrics/);
 assert.match(main,/METRICS_URL/);
 assert.match(main,/cloudSpeedChart/);
 assert.match(main,/examples_per_second/);
});
test("legacy Playground uses only a saved model on this device",()=>{
 assert.ok(playground.includes("Saved on this device"));
 assert.ok(playground.includes("findSavedCheckpoint"));
 assert.ok(playground.includes("Device storage only"));
 assert.doesNotMatch(playground,/SUPABASE|Supabase|supabase|fetchCloudCheckpoint|playground-model-checkpoint/);
 assert.doesNotMatch(playground,/<option value="cloud"/);
});
test("active website and legacy Playground do not call Supabase",()=>{
 assert.doesNotMatch(main,/SUPABASE|Supabase|supabase/);
 assert.doesNotMatch(playground,/SUPABASE|Supabase|supabase/);
});
test("Cloud Training starts through the authenticated OAuth launcher",()=>{
 assert.match(main,/id="cloudStartAction" type="button"/);
 assert.ok(main.includes('window.location.assign(API+"/auth/login")'));
 assert.ok(main.includes("sherlock_launch_ticket"));
 assert.ok(main.includes("/api/training/dispatch"));
 assert.ok(main.includes("METRICS_URL"));
 assert.ok(main.includes("v0.26.4"));
 const dashboardTag='<script id="cloud-training-dashboard">';
 const dashboardStart=main.indexOf(dashboardTag);
 const dashboardEnd=main.indexOf('</script>',dashboardStart);
 assert.ok(dashboardStart>=0&&dashboardEnd>dashboardStart,"cloud dashboard must run in its own script so unrelated page scripts cannot prevent its connection");
 const dashboardScript=main.slice(dashboardStart+dashboardTag.length,dashboardEnd);
 assert.ok(dashboardScript.includes('setupCloudTrainingDashboard'));
 assert.doesNotThrow(()=>new Function(dashboardScript));
 assert.doesNotMatch(main,/sherlock-cloud-training-dispatch|SUPABASE|Supabase|supabase/);
 assert.doesNotMatch(main,/id="cloudSessions"|id="cloudMinutes"|id="cloudMaxSteps"/);
 assert.ok(main.includes('id="cloudPlaygroundFrame"'));
 assert.ok(main.includes('id="playgroundTab"'));
 assert.ok(main.includes('id="playgroundPanel"'));
 assert.ok(main.includes("playground: ['playgroundTab', 'playgroundPanel']"));
});
test("legacy dispatch function is isolated from the active dashboard",()=>{
 const dispatch=fs.readFileSync(path.join(root,"supabase/functions/sherlock-cloud-training-dispatch/index.ts"),"utf8");
 assert.ok(dispatch.includes("GITHUB_ACTIONS_TOKEN"));
 assert.ok(dispatch.includes("actions/workflows/sherlock-cpu-cloud-training.yml/dispatches"));
 assert.ok(!main.includes("GITHUB_ACTIONS_TOKEN"));
 assert.doesNotMatch(main,/functions\/v1\/sherlock-cloud-training-dispatch/);
});
test("active dashboard does not send training inputs through Supabase",()=>{
 assert.doesNotMatch(main,/SUPABASE|Supabase|supabase/);
 assert.ok(main.includes("Press Start training to run continuously"));\n assert.ok(main.includes("data.stopped!==true"));\n assert.ok(main.includes("verified that training is idle"));
 assert.ok(main.includes("WORKFLOW_URL"));
});
test("throughput chart uses robust scaling and compact y-axis labels",()=>{
 assert.ok(main.includes('options.robustY&&all.length>=8'));
 assert.ok(main.includes('const p95=sorted[Math.min(sorted.length-1,Math.ceil((sorted.length-1)*.95))]'));
 assert.ok(main.includes('axisMax=Math.max(p95,0.5)*1.14'));
 assert.ok(main.includes('options.compactAxis&&Math.abs(value)>=1000'));
 assert.ok(main.includes('median "+fmt(median,1)'));
 assert.ok(main.includes('{robustY:true,compactAxis:true,steps:sample.map(x=>x.steps),emptyMessage:"No throughput samples have been published yet"}'));
 assert.ok(main.includes('v0.23.13'));
});

test("throughput history fills missing speed samples only within the same run and session",()=>{
 const vm=require("node:vm");
 const match=main.match(/function buildThroughputValues\(rows\)\s*\{[\s\S]*?\n  \}/);
 assert.ok(match,"throughput derivation helper must exist");
 const build=vm.runInNewContext(match[0]+"; buildThroughputValues");
 const rows=[
  {run_id:7,session_number:1,examples_per_second:500,examples:1000,recorded_at:"2026-12-12T10:00:00Z"},
  {run_id:7,session_number:1,examples_per_second:null,examples:2200,recorded_at:"2026-12-12T10:00:02Z"},
  {run_id:7,session_number:1,examples_per_second:0,examples:3400,recorded_at:"2026-12-12T10:00:04Z"},
  {run_id:8,session_number:1,examples_per_second:null,examples:5000,recorded_at:"2026-12-12T10:00:06Z"},
  {run_id:8,session_number:2,examples_per_second:null,examples:6200,recorded_at:"2026-12-12T10:00:08Z"}
 ];
 const values=build(rows);
 assert.equal(values[0],500);
 assert.equal(values[1],600);
 assert.equal(values[2],600);
 assert.ok(Number.isNaN(values[3]));
 assert.ok(Number.isNaN(values[4]));
});
test("cloud throughput history version is incremented",()=>{
 assert.ok(main.includes("v0.23.14"));
});


test("cloud training automatically restores private checkpoints and publishes public metrics",()=>{
 const runner=fs.readFileSync(path.join(root,"scripts/cloud-training-runner.cjs"),"utf8");
 const workflow=fs.readFileSync(path.join(root,".github/workflows/sherlock-cpu-cloud-training.yml"),"utf8");
 const checkpointStore=fs.readFileSync(path.join(root,"scripts/hf-checkpoint-store.py"),"utf8");
 assert.match(runner,/let remoteQueue = Promise\.resolve\(\), metricsQueue = Promise\.resolve\(\), previousRemoteCheckpoint = null, remoteResumeCheckpoint = null/);
 assert.match(runner,/runHfCheckpointStore\("download", remotePath\)/);
 assert.match(runner,/runHfMetricsStore\("download", metricsDownload\)/);
 assert.match(runner,/runHfMetricsStore\("upload", metricsPath\)/);
 assert.match(runner,/metricsStoreAvailable = true/);
 assert.match(runner,/await metricsQueue/);
 assert.match(runner,/metricsDocument\.history/);
 assert.ok(checkpointStore.includes("v2.1/latest/checkpoint.json"));
 assert.match(runner,/const resumeDocument = resumePath[\s\S]*?: remoteResumeCheckpoint/);
 assert.match(runner,/source:resumePath\?"manual-artifact":remoteCheckpointSource/);
 assert.doesNotMatch(runner,/SUPABASE|Supabase|supabase/);
 assert.doesNotMatch(workflow,/SUPABASE|Supabase|supabase/);
 assert.match(workflow,/HF_TOKEN: \$\{\{ secrets\.HF_TOKEN \}\}/);
 assert.match(workflow,/if: \$\{\{ inputs\.resume_run_id != '' \}\}/);
 assert.match(workflow,/SH_CLOUD_RESUME: \$\{\{ inputs\.resume_run_id != ''/);
 assert.match(workflow,/latest private cloud checkpoint automatically/);
 assert.match(main,/latest compatible checkpoint/);
 assert.match(main,/v0\.23\.26/);
});

test("missing legacy navigation elements cannot block Settings or Playground tab listeners",()=>{
 assert.doesNotMatch(main,/chat: \['chatTab', 'chatPanel'\]|benchmark: \['benchmarkTab', 'benchmarkPanel'\]/);
 assert.match(main,/const tab = \$\(tabId\);\s*if \(tab\) tab\.addEventListener\('click', \(\) => setTab\(name\)\);/);
 assert.match(main,/Number\.isFinite\(bestAccuracy\)&&bestAccuracy>=0&&bestAccuracy<=100/);
 assert.match(main,/Number\.isFinite\(accuracy\)&&accuracy>=0&&accuracy<=100/);
});

test("workspace navigation buttons are stacked in the left sidebar",()=>{
 const styles=fs.readFileSync(path.join(root,"workspace.css"),"utf8");
 assert.match(styles,/\.sidebar\{[^}]*flex-direction:column/s);
 assert.match(styles,/\.sidebar \.tabs\{[^}]*flex-direction:column/s);
 assert.match(styles,/\.sidebar \.tab\{[^}]*width:100%/s);
});
