"use strict";
const test=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const root=path.resolve(__dirname,"..");
const main=fs.readFileSync(path.join(root,"index.html"),"utf8");
const playground=fs.readFileSync(path.join(root,"playground/index.html"),"utf8");
const edge=fs.readFileSync(path.join(root,"supabase/functions/playground-model-checkpoint/index.ts"),"utf8");

test("cloud throughput graph redraws after the cloud tab becomes visible",()=>{
 assert.match(main,/sherlock-cloud-tab-open/);
 assert.match(main,/ResizeObserver/);
 assert.match(main,/lastReportsSeriesId/);
 assert.match(main,/cloudSpeedChart/);
 assert.match(main,/examples_per_second/);
});
test("playground defaults to the latest cloud checkpoint and supports device fallback",()=>{
 assert.match(playground,/<option value="cloud" selected>Latest cloud checkpoint<\/option>/);
 assert.match(playground,/<option value="device">Saved on this device<\/option>/);
 assert.match(playground,/fetchCloudCheckpoint/);
 assert.match(playground,/functions\/v1\/playground-model-checkpoint/);
 assert.match(playground,/crypto\.subtle\.digest/);
 assert.match(playground,/model_buffer_sha256/);
});
test("checkpoint signer keeps service credentials server-side and returns a short-lived signed URL",()=>{
 assert.match(edge,/SUPABASE_SERVICE_ROLE_KEY|SUPABASE_SECRET_KEYS/);
 assert.match(edge,/object\/sign/);
 assert.match(edge,/expiresIn/);
 assert.doesNotMatch(playground,/SUPABASE_SERVICE_ROLE_KEY|SUPABASE_SECRET_KEYS/);
});

test("Cloud Training starts the supported workflow from the dashboard and exposes its editable inputs",()=>{
 assert.match(main,/id="cloudStartAction" type="button"/);
 assert.doesNotMatch(main,/id="cloudStartAction" href=/);
 assert.ok(main.includes("functions/v1/sherlock-cloud-training-dispatch"));
 for(const id of ["cloudSessions","cloudMinutes","cloudMaxSteps","cloudResumeSession","cloudResumeRunId","cloudDetailedProfile"])assert.ok(main.includes('id="'+id+'"'));
 assert.ok(main.includes('id="cloudPlaygroundFrame"'));
 assert.ok(main.includes("v0.23.12"));
});
test("cloud training dispatch keeps the GitHub token server-side and validates workflow inputs",()=>{
 const dispatch=fs.readFileSync(path.join(root,"supabase/functions/sherlock-cloud-training-dispatch/index.ts"),"utf8");
 assert.ok(dispatch.includes("GITHUB_ACTIONS_TOKEN"));
 assert.ok(dispatch.includes("actions/workflows/sherlock-cpu-cloud-training.yml/dispatches"));
 for(const key of ["training_minutes","max_steps","detailed_profile","resume_run_id"])assert.ok(dispatch.includes(key));
 assert.ok(!main.includes("GITHUB_ACTIONS_TOKEN"));
});

test("cloud dispatch accepts numeric input using digit validation",()=>{
 const dispatch=fs.readFileSync(path.join(root,"supabase/functions/sherlock-cloud-training-dispatch/index.ts"),"utf8");
 assert.ok(dispatch.includes("/^\\\\d+$/")===false);
 assert.ok(dispatch.includes("/^\\d+$/"));
 assert.ok(dispatch.includes("/^\\d{1,20}$/"));
 assert.ok(main.includes("/^\\d+$/"));
});

test("throughput chart uses robust scaling and compact y-axis labels",()=>{
 assert.ok(main.includes('options.robustY&&all.length>=8'));
 assert.ok(main.includes('const p95=sorted[Math.min(sorted.length-1,Math.ceil((sorted.length-1)*.95))]'));
 assert.ok(main.includes('axisMax=Math.max(p95,0.5)*1.14'));
 assert.ok(main.includes('options.compactAxis&&Math.abs(value)>=1000'));
 assert.ok(main.includes('median "+fmt(median,1)'));
 assert.ok(main.includes('{robustY:true,compactAxis:true}'));
 assert.ok(main.includes('v0.23.13'));
});
