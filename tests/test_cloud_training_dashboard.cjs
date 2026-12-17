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
  assert.ok(html.includes('id="cloudManageAction"'));
});

test("Cloud dashboard reads public Hugging Face metrics and shows diagnostics", () => {
  for (const id of ["cloudLossChart", "cloudSpeedChart", "cloudTrainLoss", "cloudValLoss", "cloudAccuracy", "cloudBestAccuracy", "cloudReportHistory", "cloudRuntimeProfile", "cloudProfileMeta"]) {
    assert.ok(html.includes('id="' + id + '"'));
  }
  assert.ok(html.includes("setInterval(refresh,15000)"));
  assert.ok(html.includes("sherlock-ai-v2-1-metrics/resolve/main/metrics.json"));
  assert.ok(html.includes("sherlock-ai-cloud-metrics"));
  assert.ok(html.includes("document.history"));
  assert.doesNotMatch(html, /SUPABASE|Supabase|supabase/);
  assert.ok(html.includes("runtime_profile"));
  assert.ok(html.includes("comparable_diagnostics"));
  assert.ok(html.includes("Worker Bottleneck Profile"));
  assert.ok(html.includes("v0.25.8"));
  assert.ok(html.includes('durationConfig.sessionMinutes.join(",")'));
  assert.ok(html.includes('METRICS_URL+"?t="+Date.now()'));
  assert.ok(html.includes("id=\"cloudDurationHours\""));
  assert.ok(html.includes("id=\"cloudDurationMinutes\""));
  assert.ok(html.includes("type=\"number\" inputmode=\"numeric\""));
  assert.ok(html.includes("function parseTrainingDuration(hoursValue,minutesValue)"));
  assert.ok(html.includes("id=\"cloudOpenDurationWorkflow\""));
});

test("Cloud start is captured before the large application script and gives feedback before storage", () => {
  const script = html.match(/<script id="cloud-launch-capture">([\s\S]*?)<\/script>/);
  assert.ok(script, "early cloud launcher capture script must exist");
  assert.ok(html.indexOf('id="cloud-launch-capture"') < html.indexOf("</head>"));
  assert.ok(html.indexOf('id="cloud-launch-capture"') < html.indexOf('src="dataset-range-loader.js'));
  assert.ok(script[1].includes('document.addEventListener("click"'));
  assert.ok(script[1].includes('event.stopImmediatePropagation()'));
  assert.ok(script[1].indexOf('button.textContent="Waking secure launcher…";') <
    script[1].indexOf('window.sessionStorage.setItem'));
  assert.ok(script[1].includes('window.fetch("https://sherlock-ai-launcher.onrender.com/healthz"'));
  assert.ok(script[1].includes('window.location.assign("https://sherlock-ai-launcher.onrender.com/auth/login")'));
});

test("Sign-in is a separate action and does not dispatch training",async()=>{
 const script=html.match(/<script id="cloud-launch-capture">([\\s\\S]*?)<\\/script>/);assert.ok(script);
 let handler,assigned,calls=0;
 const sign={disabled:false,hidden:false,textContent:"Sign in with GitHub ↗",setAttribute(){},removeAttribute(){}},start={disabled:false,hidden:false,textContent:"Start training ↗"};
 const els={cloudSignInAction:sign,cloudStartAction:start,cloudSignedInState:{hidden:true},cloudControlNote:{textContent:""}};
 const document={addEventListener(t,h,c){handler=h;assert.equal(c,true);},getElementById(id){return els[id]||null;}};
 const window={sessionStorage:{getItem(){return null;},removeItem(){}},AbortController:class{constructor(){this.signal={};}abort(){}},setTimeout(){return 1;},clearTimeout(){},async fetch(url){calls++;assert.equal(url,"https://sherlock-ai-launcher.onrender.com/healthz");return{ok:true,json:async()=>({ok:true,configured:true})};},location:{assign(url){assigned=url;}}};
 vm.runInNewContext(script[1],{document,window,Number,String,Math,Array,JSON,Date,CustomEvent:function(){}});
 await handler({target:{closest(s){return s==="#cloudSignInAction"?sign:null;}},preventDefault(){},stopImmediatePropagation(){}});
 assert.equal(calls,1);assert.equal(assigned,"https://sherlock-ai-launcher.onrender.com/auth/login");
});
test("Start training dispatches the selected duration with the one-use sign-in ticket",async()=>{
 const script=html.match(/<script id="cloud-launch-capture">([\\s\\S]*?)<\\/script>/);let handler,body,auth;
 const values={sherlockCloudLaunchTicketV1:"ticket",sherlockCloudLaunchTicketExpiryV1:String(Date.now()+60000)};
 const storage={getItem(k){return values[k]||null;},removeItem(k){delete values[k];}};
 const sign={hidden:true,disabled:false,textContent:"Sign in with GitHub ↗",setAttribute(){},removeAttribute(){}},start={hidden:false,disabled:false,textContent:"Start training ↗",setAttribute(){},removeAttribute(){}};
 const els={cloudSignInAction:sign,cloudStartAction:start,cloudSignedInState:{hidden:true},cloudDurationHours:{value:"7"},cloudDurationMinutes:{value:"20"},cloudDurationStatus:{textContent:"",classList:{add(){}}},cloudControlNote:{textContent:""}};
 const document={addEventListener(t,h){handler=h;},getElementById(id){return els[id]||null;}};
 const window={sessionStorage:storage,AbortController:class{constructor(){this.signal={};}},setTimeout(){return 1;},clearTimeout(){},async fetch(url,o){auth=o.headers.Authorization;body=JSON.parse(o.body);return{ok:true,json:async()=>({accepted:true})};},dispatchEvent(){}};
 vm.runInNewContext(script[1],{document,window,Number,String,Math,Array,JSON,Date,CustomEvent:function(){}});
 await handler({target:{closest(s){return s==="#cloudStartAction"?start:null;}},preventDefault(){},stopImmediatePropagation(){}});
 assert.equal(auth,"Bearer ticket");assert.deepEqual(JSON.parse(JSON.stringify(body)),{sessions:"2",training_minutes:345,session_minutes:"220,220",max_steps:0,detailed_profile:false,resume_run_id:"",resume_session:"3"});
 assert.equal(values.sherlockCloudLaunchTicketV1,undefined);assert.equal(start.textContent,"Training started ✓");
});
test("Start training without a ticket prompts sign-in rather than reporting a false signed-in state",async()=>{
 const script=html.match(/<script id="cloud-launch-capture">([\\s\\S]*?)<\\/script>/);let handler;
 const sign={hidden:false,disabled:false},start={hidden:false,disabled:false,textContent:"Start training ↗"};
 const els={cloudSignInAction:sign,cloudStartAction:start,cloudSignedInState:{hidden:true},cloudDurationHours:{value:"2"},cloudDurationMinutes:{value:"0"},cloudControlNote:{textContent:""}};
 const document={addEventListener(t,h){handler=h;},getElementById(id){return els[id]||null;}};
 const window={sessionStorage:{getItem(){return null;},removeItem(){}},AbortController:class{constructor(){this.signal={};}},setTimeout(){return 1;},clearTimeout(){}};
 vm.runInNewContext(script[1],{document,window,Number,String,Math,Array,JSON,Date,CustomEvent:function(){}});
 await handler({target:{closest(s){return s==="#cloudStartAction"?start:null;}},preventDefault(){},stopImmediatePropagation(){}});
 assert.match(els.cloudControlNote.textContent,/Sign in with GitHub first/);assert.equal(sign.hidden,false);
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

test("Duration continue opens GitHub synchronously before awaiting clipboard access", () => {
  const start = html.indexOf('durationOpen?.addEventListener("click",async()=>{');
  const end = html.indexOf("\n  });", start);
  assert.ok(start >= 0 && end > start, "duration continue handler must be present");
  const handler = html.slice(start, end);
  assert.ok(handler.indexOf("window.open(WORKFLOW_URL") >= 0);
  assert.ok(handler.indexOf("window.open(WORKFLOW_URL") < handler.indexOf("await navigator.clipboard.writeText(values)"));
});

test("OAuth callback stores the ticket, hides sign-in and enables training",()=>{
 const callback=html.slice(html.indexOf("function completeOAuthLaunch()"),html.indexOf("completeOAuthLaunch();"));
 assert.ok(callback.includes('sessionStorage.setItem("sherlockCloudLaunchTicketV1",ticket)'));
 assert.ok(callback.includes("if(signIn)signIn.hidden=true"));
 assert.ok(callback.includes('if(startButton){startButton.textContent="Start training ↗";startButton.disabled=false;}'));
 assert.ok(html.includes("window.history.replaceState(null,document.title,window.location.pathname+window.location.search)"));
});
test("Cloud start uses the isolated OAuth launcher and dispatches the saved duration plan", () => {
  assert.ok(html.includes('const LAUNCH_API_URL="https://sherlock-ai-launcher.onrender.com"'));
  const launchScript=html.match(/<script id="cloud-launch-capture">([\s\S]*?)<\/script>/);
  assert.ok(launchScript);
  assert.ok(launchScript[1].includes('window.sessionStorage.setItem("sherlockCloudLaunchPlanV1"'));
  assert.ok(launchScript[1].includes('window.location.assign("https://sherlock-ai-launcher.onrender.com/auth/login")'));
  assert.ok(launchScript[1].includes('window.fetch("https://sherlock-ai-launcher.onrender.com/healthz"'));
  assert.ok(html.includes('"Authorization":"Bearer "+ticket'));
  assert.ok(html.includes('"/api/training/dispatch"'));
  assert.ok(launchScript[1].includes('sessionMinutes.join(",")'));
  assert.ok(!html.includes('cloudStartButton?.addEventListener("click",async()=>{'));
  assert.ok(!launchScript[1].includes("window.open(WORKFLOW_URL"));
  const callback=html.slice(html.indexOf("function completeOAuthLaunch()"),html.indexOf("completeOAuthLaunch();"));
  assert.ok(callback.includes('setButton("Start training…",true)'));
  assert.ok(callback.includes('setButton("Start training ↗",false)'));
  assert.ok(callback.includes('setButton("Sign in & start training ↗",false)'));
});
