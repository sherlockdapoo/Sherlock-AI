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
  assert.ok(html.includes("v0.25.7"));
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

test("Cloud start click runs the health check and opens sign-in in a browser-like harness", async () => {
  const script = html.match(/<script id="cloud-launch-capture">([\s\S]*?)<\/script>/);
  assert.ok(script);
  let clickHandler, captureFlag, storedPlan, assignedUrl;
  const calls = [];
  const button = {
    disabled:false, textContent:"Sign in & start training ↗", attrs:{},
    setAttribute(k,v){this.attrs[k]=v;}, removeAttribute(k){delete this.attrs[k];}
  };
  const elements = {
    cloudStartAction:button, cloudDurationHours:{value:"2"}, cloudDurationMinutes:{value:"0"},
    cloudControlNote:{textContent:""}, cloudDurationStatus:{textContent:""}
  };
  const document = {
    addEventListener(type,handler,capture){assert.equal(type,"click");clickHandler=handler;captureFlag=capture;},
    getElementById(id){return elements[id]||null;}
  };
  const window = {
    sessionStorage:{setItem(key,value){storedPlan={key,value};}},
    AbortController:class{constructor(){this.signal={};}abort(){}},
    setTimeout(){return 1;},clearTimeout(){},
    async fetch(url,options){calls.push({url,options});return {ok:true,status:200,async json(){return {ok:true,configured:true};}};},
    location:{assign(url){assignedUrl=url;}}
  };
  vm.runInNewContext(script[1],{document,window,Number,String,Math,Array,JSON});
  const event={target:{closest(selector){return selector==="#cloudStartAction"?button:null;}},preventDefault(){},stopImmediatePropagation(){}};
  await clickHandler(event);
  assert.equal(captureFlag,true);
  assert.equal(button.textContent,"Opening GitHub sign-in…");
  assert.equal(button.disabled,true);
  assert.equal(calls.length,1);
  assert.equal(calls[0].url,"https://sherlock-ai-launcher.onrender.com/healthz");
  assert.equal(assignedUrl,"https://sherlock-ai-launcher.onrender.com/auth/login");
  assert.equal(storedPlan.key,"sherlockCloudLaunchPlanV1");
  assert.deepEqual(JSON.parse(storedPlan.value),{
    sessions:"1",training_minutes:345,session_minutes:"120",max_steps:0,
    detailed_profile:false,resume_run_id:"",resume_session:"3"
  });
});

test("Cloud start reports storage failure instead of appearing inert", async () => {
  const script = html.match(/<script id="cloud-launch-capture">([\s\S]*?)<\/script>/);
  let clickHandler;
  const button={disabled:false,textContent:"Sign in & start training ↗",setAttribute(){},removeAttribute(){}};
  const elements={cloudStartAction:button,cloudDurationHours:{value:"2"},cloudDurationMinutes:{value:"0"},
    cloudControlNote:{textContent:""},cloudDurationStatus:{textContent:""}};
  let fetchCalled=false;
  const document={addEventListener(type,handler){clickHandler=handler;},getElementById(id){return elements[id]||null;}};
  const window={sessionStorage:{setItem(){throw new Error("storage blocked");}},
    AbortController:class{constructor(){this.signal={};}},setTimeout(){return 1;},clearTimeout(){},
    async fetch(){fetchCalled=true;return {ok:true,json:async()=>({ok:true,configured:true})};},
    location:{assign(){}}};
  vm.runInNewContext(script[1],{document,window,Number,String,Math,Array,JSON});
  await clickHandler({target:{closest:()=>button},preventDefault(){},stopImmediatePropagation(){}});
  assert.equal(button.disabled,false);
  assert.equal(button.textContent,"Sign in & start training ↗");
  assert.match(elements.cloudControlNote.textContent,/storage blocked/);
  assert.equal(fetchCalled,false);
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

test("OAuth callback uses the browser History API, not the shadowed metrics history array", () => {
  assert.ok(html.includes("window.history.replaceState(null,document.title,window.location.pathname+window.location.search)"));
  assert.ok(!/\n\s*history\.replaceState\(/.test(html));
  assert.ok(html.includes("const $c=id=>document.getElementById(id);const history=[]"));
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
