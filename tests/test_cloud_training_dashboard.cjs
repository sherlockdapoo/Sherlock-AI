const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const html = fs.readFileSync(require("node:path").join(__dirname, "..", "index.html"), "utf8");
const workflow = fs.readFileSync(require("node:path").join(__dirname, "..", ".github", "workflows", "sherlock-cpu-cloud-training.yml"), "utf8");

test("Cloud Training is the default home and Settings remains reachable", () => {
  const start = html.indexOf('<nav class="tabs"');
  const end = html.indexOf("</nav>", start);
  const nav = start >= 0 && end >= 0 ? html.slice(start, end + 6) : "";
  assert.ok(nav.includes('id="cloudTab"') && nav.includes('aria-selected="true"'));
  assert.ok(nav.indexOf('id="cloudTab"') < nav.indexOf('id="settingsTab"'));
  assert.ok(!nav.includes('id="neuralTab"'));
  assert.ok(html.includes('<section class="panel active cloud-panel" id="cloudPanel"'));
  assert.ok(html.includes('id="neuralPanel"'));
  assert.ok(html.includes('id="legacyNeuralLink"'));
  assert.ok(html.includes('id="cloudStartAction"'));
  assert.ok(html.includes('id="cloudStopAction"'));
});

test("Cloud dashboard reads public Hugging Face metrics and shows diagnostics", () => {
  for (const id of ["cloudLossChart", "cloudSpeedChart", "cloudAccuracyChart", "cloudTrainLoss", "cloudValLoss", "cloudAccuracy", "cloudBestAccuracy", "cloudReportHistory", "cloudRuntimeProfile", "cloudProfileMeta"]) {
    assert.ok(html.includes('id="' + id + '"'));
  }
  assert.ok(html.includes("setInterval(refresh,15000)"));
  assert.ok(html.includes("/api/training/metrics"));
  assert.ok(html.indexOf('const LAUNCH_API_URL="https://sherlock-ai-launcher.onrender.com"') < html.indexOf('const METRICS_URL=LAUNCH_API_URL+"/api/training/metrics"'));
  assert.ok(html.includes("sherlock-ai-cloud-metrics"));
  assert.ok(html.includes("document.history"));
  assert.doesNotMatch(html, /SUPABASE|Supabase|supabase/);
  assert.ok(html.includes("runtime_profile"));
  assert.ok(html.includes("comparable_diagnostics"));
  assert.ok(html.includes("Worker Bottleneck Profile"));
  assert.ok(html.includes("v0.27.3"));
  assert.ok(html.includes('session_minutes:parts.join(",")'));
  assert.ok(html.includes('METRICS_URL+"?t="+Date.now()'));
  assert.ok(html.includes("id=\"cloudDurationHours\""));
  assert.ok(html.includes("id=\"cloudDurationMinutes\""));
  assert.ok(html.includes("type=\"number\" inputmode=\"numeric\""));
  assert.ok(html.includes("function parseTrainingDuration(hoursValue,minutesValue)"));
  assert.ok(html.includes('id="cloudStartAction"'));
});

test("Start training automatically initiates secure OAuth when no launch ticket exists",()=>{
 const script=html.match(/<script id="cloud-launch-capture">([\s\S]*?)<\/script>/);assert.ok(script);
 assert.ok(script[1].includes('document.addEventListener("click"'));
 assert.ok(script[1].includes("beginOAuth(plan)"));
 assert.ok(script[1].includes('window.location.assign(API+"/auth/login")'));
 assert.ok(script[1].includes("sessionStorage.setItem(STORAGE,JSON.stringify(plan))"));
 assert.ok(!html.includes('id="cloudSignInAction" type="button"'));
});
test("OAuth return automatically dispatches the saved training duration",()=>{
 const script=html.slice(html.indexOf('<script id="cloud-launch-capture">'),html.indexOf("</script>",html.indexOf('<script id="cloud-launch-capture">')));
 assert.ok(script.includes('params.get("sherlock_launch_ticket")'));
 assert.ok(script.includes("if(returnedTicket&&!authError)"));
 assert.ok(script.includes("dispatch(plan,true)"));
 assert.ok(script.includes('window.fetch(API+"/api/training/dispatch"'));
});
test("A stale launch ticket automatically retries OAuth",()=>{
 const script=html.slice(html.indexOf('<script id="cloud-launch-capture">'),html.indexOf("</script>",html.indexOf('<script id="cloud-launch-capture">')));
 assert.ok(script.includes("response.status===401&&retryAuth"));
 assert.ok(script.includes("beginOAuth(plan)"));
});
test("combined GitHub Actions and job polling stays below the anonymous API request budget", () => {
  assert.ok(html.includes("if(Date.now()-lastGithubPoll<150000)return;"));
  assert.ok(html.includes("setInterval(refresh,15000)"),"Hugging Face metrics should remain independently refreshed");
});

test("Main application JavaScript parses after the cloud dashboard integration", () => {
  const scripts = [...html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g)].map(m => m[1]).filter(s => s.trim());
  assert.ok(scripts.length >= 1);
  for (const source of scripts) new vm.Script(source);
});

test("Duration planner accepts a blank box and splits the requested time exactly", () => {
  const start = html.indexOf("function parseTrainingDuration(hoursValue,minutesValue){");
  const end = html.indexOf("\n  function updateDurationPlan()", start);
  assert.ok(start >= 0 && end > start, "duration parser must be present");
  const parserSource = html.slice(start, end).trim();
  const parseTrainingDuration = vm.runInNewContext("(" + parserSource + ")");
  assert.deepEqual(
    JSON.parse(JSON.stringify(parseTrainingDuration("", "30"))),
    {totalMinutes:30,sessions:1,sessionMinutes:[30],minutesPerSession:30,scheduledMinutes:30}
  );
  assert.deepEqual(
    JSON.parse(JSON.stringify(parseTrainingDuration("7", "20"))),
    {totalMinutes:440,sessions:2,sessionMinutes:[220,220],minutesPerSession:220,scheduledMinutes:440}
  );
  assert.deepEqual(
    JSON.parse(JSON.stringify(parseTrainingDuration("5", "47"))),
    {totalMinutes:347,sessions:2,sessionMinutes:[174,173],minutesPerSession:174,scheduledMinutes:347}
  );
  assert.deepEqual(
    JSON.parse(JSON.stringify(parseTrainingDuration("17", "15"))),
    {totalMinutes:1035,sessions:3,sessionMinutes:[345,345,345],minutesPerSession:345,scheduledMinutes:1035}
  );
  assert.equal(parseTrainingDuration("", ""), null);
  assert.equal(parseTrainingDuration("2", "60"), null);
  assert.equal(parseTrainingDuration("18", "0"), null);
});

test("Cloud workflow validates and applies exact per-session duration inputs", () => {
  assert.match(workflow, /session_minutes:/);
  assert.match(workflow, /values\.length!==count/);
  assert.match(workflow, /values\.some\(v=>!Number\.isInteger\(v\)\|\|v<1\|\|v>345\)/);
  for (const session of [1, 2, 3]) {
    assert.ok(workflow.includes("id: resolve-duration-" + session));
    assert.ok(workflow.includes("steps.resolve-duration-" + session + ".outputs.minutes"));
  }
});


test("Start training remains clickable while duration is edited and validates on click",()=>{
 assert.ok(html.includes("if(durationStart)durationStart.disabled=false;"));
 assert.ok(html.includes("total<1||total>1035"));
 assert.ok(html.includes("Enter whole numbers. Minutes must be 0–59"));
});
test("Duration planner places the real Start training action immediately after the duration controls",()=>{
 assert.ok(html.includes('id="cloudDurationHours"'));
 assert.ok(html.includes('id="cloudDurationMinutes"'));
 assert.ok(html.includes('id="cloudStartAction" type="button">Start training</button>'));
 assert.ok(html.includes("if(durationStart)durationStart.disabled=false;"));
  assert.ok(html.includes('id="cloudStartAction"'));
});



test("Cloud launch separates GitHub sign-in from training dispatch",()=>{
 assert.ok(!html.includes('id="cloudSignInAction" type="button"'));
 assert.ok(html.includes('id="cloudSignedInState"'));
 assert.ok(html.includes('id="cloudStartAction"'));
 assert.ok(html.includes('const API="https://sherlock-ai-launcher.onrender.com"'));
 assert.ok(html.includes('"/api/training/dispatch"'));
 assert.ok(html.includes("sherlockCloudLaunchTicketV1"));
 assert.ok(!html.includes("sherlockCloudLaunchPlanV1"));
 assert.ok(html.includes("v0.26.4"));
});


test("Training controls keep the primary action prominent and disabled copy readable",()=>{
 assert.ok(html.includes(".duration-actions #cloudStartAction{order:-1;width:100%;min-height:56px"));
 assert.ok(!html.includes("cloudCopyDuration"));
 assert.ok(html.includes(".duration-launcher{display:grid;gap:12px"));
 assert.ok(html.includes("background:linear-gradient(135deg,#168b78,#086b5f)"));
});



test("The duplicate GitHub sign-in button is removed from the training controls",()=>{
 assert.ok(!html.includes('<button class="cloud-action" id="cloudSignInAction"'));
 assert.ok(html.includes('id="cloudSignedInState" role="status"'));
});


test("Duration controls use the page palette and have no copy-settings action",()=>{
 assert.ok(!html.includes("cloudCopyDuration"));
 assert.ok(!html.includes("Copy calculated settings"));
 assert.ok(html.includes(".duration-launcher{display:grid;gap:12px"));
 assert.ok(html.includes(".duration-launcher input{width:100%;min-height:48px"));
});


test("Cloud training controls contain only Start and Stop with continuous checkpointed sessions",()=>{
 assert.ok(html.includes('id="cloudStartAction" type="button">Start training</button>'));
 assert.ok(html.includes('id="cloudStopAction" type="button">Stop training</button>'));
 assert.doesNotMatch(html,/cloudDurationHours|cloudDurationMinutes|cloudDurationPlan|parseTrainingDuration/);
 assert.ok(html.includes('session_minutes:"345,345,345"'));
 assert.ok(html.includes('"/api/training/stop"'));
 assert.ok(html.includes("It will continue through checkpointed sessions until you press Stop training"));
});
