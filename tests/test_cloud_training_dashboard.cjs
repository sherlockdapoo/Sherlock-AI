const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const html = fs.readFileSync(path.join(__dirname,"..","index.html"),"utf8");
const workflow = fs.readFileSync(path.join(__dirname,"..",".github","workflows","sherlock-cpu-cloud-training.yml"),"utf8");

test("Cloud Training is the default home and Settings remains reachable",()=>{
 const start=html.indexOf('<nav class="tabs"'),end=html.indexOf("</nav>",start),nav=start>=0&&end>=0?html.slice(start,end+6):"";
 assert.ok(nav.includes('id="cloudTab"')&&nav.includes('aria-selected="true"'));
 assert.ok(nav.indexOf('id="cloudTab"')<nav.indexOf('id="settingsTab"'));
 assert.ok(html.includes('<section class="panel active cloud-panel" id="cloudPanel"'));
 assert.ok(html.includes('id="settingsTab"'));
});
test("Cloud dashboard retains live metrics, charts and diagnostics",()=>{
 for(const id of ["cloudLossChart","cloudSpeedChart","cloudAccuracyChart","cloudTrainLoss","cloudValLoss","cloudAccuracy","cloudBestAccuracy","cloudReportHistory","cloudRuntimeProfile","cloudProfileMeta"])assert.ok(html.includes('id="'+id+'"'));
 assert.ok(html.includes("/api/training/metrics"));
 assert.ok(html.includes("Worker Bottleneck Profile"));
 assert.ok(html.includes("setInterval(refresh,15000)"));
});
test("Training controls expose only Start and Stop with no duration selector",()=>{
 assert.ok(html.includes('id="cloudStartAction" type="button">Start training</button>'));
 assert.ok(html.includes('id="cloudStopAction" type="button">Stop training</button>'));
 assert.doesNotMatch(html,/cloudDurationHours|cloudDurationMinutes|cloudDurationPlan|parseTrainingDuration/);
 assert.ok(html.includes('session_minutes:"330,330,330"'));
 assert.ok(html.includes("training_minutes:330"));
 assert.doesNotMatch(html,/training_minutes:345|session_minutes:"345,345,345"/);
 assert.ok(html.includes('"/api/training/stop"'));
 assert.ok(html.includes("until you press Stop training"));
});
test("Start and Stop use secure one-use OAuth tickets",()=>{
 const match=html.match(/<script id="cloud-launch-capture">([\s\S]*?)<\/script>/);
 assert.ok(match);
 for(const value of ["beginOAuth(action)","/api/training/dispatch","/api/training/stop","sherlockCloudPendingActionV2"])assert.ok(match[1].includes(value));
 assert.ok(match[1].includes('window.location.assign(API+"/auth/login")'));
});
test("Cloud workflow automatically chains checkpoint-resuming sessions until cancellation",()=>{
 assert.match(workflow,/auto_continue:[\s\S]*?default: true[\s\S]*?type: boolean/);
 assert.match(workflow,/needs: \[train-1, train-2, train-3\]/);
 assert.match(workflow,/inputs\.auto_continue/);
 assert.match(workflow,/createWorkflowDispatch/);
 assert.match(workflow,/resume_run_id: ""/);
 assert.match(workflow,/max_steps: "0"/);
 assert.doesNotMatch(workflow,/continuation_count|< 1000/);
 assert.equal((workflow.match(/Restore verified V2\.1 corpus cache/g)||[]).length,3);
});
test("All embedded JavaScript parses",()=>{
 const scripts=[...html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g)].map(m=>m[1]).filter(s=>s.trim());
 assert.ok(scripts.length>0);
 for(const source of scripts)new vm.Script(source);
});
