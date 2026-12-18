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
  assert.ok(html.includes("v0.25.14"));
  assert.ok(html.includes('session_minutes:parts.join(",")'));
  assert.ok(html.includes('METRICS_URL+"?t="+Date.now()'));
  assert.ok(html.includes("id=\"cloudDurationHours\""));
  assert.ok(html.includes("id=\"cloudDurationMinutes\""));
  assert.ok(html.includes("type=\"number\" inputmode=\"numeric\""));
  assert.ok(html.includes("function parseTrainingDuration(hoursValue,minutesValue)"));
  assert.ok(html.includes('id="cloudStartAction"'));
});

test("Cloud start is captured before the large application script and gives feedback before storage", () => {
  const script = html.match(/<script id="cloud-launch-capture">([\s\S]*?)<\/script>/);
  assert.ok(script, "early cloud launcher capture script must exist");
  assert.ok(html.indexOf('id="cloud-launch-capture"') < html.indexOf("</head>"));
  assert.ok(html.indexOf('id="cloud-launch-capture"') < html.indexOf('src="dataset-range-loader.js'));
  assert.ok(script[1].includes('document.addEventListener("click"'));
  assert.ok(script[1].includes('event.stopImmediatePropagation()'));
  assert.ok(script[1].includes('button(sign,"Connecting to GitHub…",true)'));
  assert.ok(script[1].includes('button(start,"Submitting training…",true)'));
  assert.ok(script[1].includes('window.fetch(API+"/healthz"'));
  assert.ok(script[1].includes('window.location.assign(API+"/auth/login")'));
});

test("Sign-in is a separate action and does not dispatch training",async()=>{
 const script=html.match(/<script id="cloud-launch-capture">([\s\S]*?)<\/script>/);assert.ok(script);
 let handler,assigned,calls=0;
 const sign={disabled:false,hidden:false,textContent:"Sign in with GitHub ↗",setAttribute(){},removeAttribute(){}},start={disabled:false,hidden:false,textContent:"Start training ↗"};
 const els={cloudSignInAction:sign,cloudStartAction:start,cloudSignedInState:{hidden:true},cloudControlNote:{textContent:""}};
 const document={addEventListener(t,h,c){handler=h;assert.equal(c,true);},getElementById(id){return els[id]||null;}};
 const window={sessionStorage:{getItem(){return null;},removeItem(){}},AbortController:class{constructor(){this.signal={};}abort(){}},setTimeout(){return 1;},clearTimeout(){},async fetch(url){calls++;assert.equal(url,"https://sherlock-ai-launcher.onrender.com/healthz");return{ok:true,json:async()=>({ok:true,configured:true})};},location:{assign(url){assigned=url;}}};
 vm.runInNewContext(script[1],{document,window,Number,String,Math,Array,JSON,Date,URLSearchParams,CustomEvent:function(){}});
 await handler({target:{closest(s){return s==="#cloudSignInAction"?sign:null;}},preventDefault(){},stopImmediatePropagation(){}});
 assert.equal(calls,1);assert.equal(assigned,"https://sherlock-ai-launcher.onrender.com/auth/login");
});
test("Start training dispatches the selected duration with the one-use sign-in ticket",async()=>{
 const script=html.match(/<script id="cloud-launch-capture">([\s\S]*?)<\/script>/);let handler,body,auth;
 const values={sherlockCloudLaunchTicketV1:"ticket",sherlockCloudLaunchTicketExpiryV1:String(Date.now()+60000)};
 const storage={getItem(k){return values[k]||null;},removeItem(k){delete values[k];}};
 const sign={hidden:true,disabled:false,textContent:"Sign in with GitHub ↗",setAttribute(){},removeAttribute(){}},start={hidden:false,disabled:false,textContent:"Start training ↗",setAttribute(){},removeAttribute(){}};
 const els={cloudSignInAction:sign,cloudStartAction:start,cloudSignedInState:{hidden:true},cloudDurationHours:{value:"7"},cloudDurationMinutes:{value:"20"},cloudDurationStatus:{textContent:"",classList:{add(){}}},cloudControlNote:{textContent:""}};
 const document={addEventListener(t,h){handler=h;},getElementById(id){return els[id]||null;}};
 const window={sessionStorage:storage,AbortController:class{constructor(){this.signal={};}},setTimeout(){return 1;},clearTimeout(){},async fetch(url,o){auth=o.headers.Authorization;body=JSON.parse(o.body);return{ok:true,json:async()=>({accepted:true})};},dispatchEvent(){}};
 vm.runInNewContext(script[1],{document,window,Number,String,Math,Array,JSON,Date,URLSearchParams,CustomEvent:function(){}});
 await handler({target:{closest(s){return s==="#cloudStartAction"?start:null;}},preventDefault(){},stopImmediatePropagation(){}});
 assert.equal(auth,"Bearer ticket");assert.deepEqual(JSON.parse(JSON.stringify(body)),{sessions:"2",training_minutes:345,session_minutes:"220,220",max_steps:0,detailed_profile:false,resume_run_id:"",resume_session:"3"});
 assert.equal(values.sherlockCloudLaunchTicketV1,undefined);assert.equal(start.textContent,"Training started ✓");
});
test("Start training without a ticket prompts sign-in rather than reporting a false signed-in state",async()=>{
 const script=html.match(/<script id="cloud-launch-capture">([\s\S]*?)<\/script>/);let handler;
 const sign={hidden:false,disabled:false},start={hidden:false,disabled:false,textContent:"Start training ↗"};
 const els={cloudSignInAction:sign,cloudStartAction:start,cloudSignedInState:{hidden:true},cloudDurationHours:{value:"2"},cloudDurationMinutes:{value:"0"},cloudControlNote:{textContent:""}};
 const document={addEventListener(t,h){handler=h;},getElementById(id){return els[id]||null;}};
 const window={sessionStorage:{getItem(){return null;},removeItem(){}},AbortController:class{constructor(){this.signal={};}},setTimeout(){return 1;},clearTimeout(){}};
 vm.runInNewContext(script[1],{document,window,Number,String,Math,Array,JSON,Date,URLSearchParams,CustomEvent:function(){}});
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

test("Signed-in cloud controls hide sign-in despite action display styling",()=>{
 assert.ok(html.includes(".cloud-action[hidden],.cloud-control-grid.is-signed-in #cloudSignInAction{display:none!important}"));
 assert.ok(html.includes("if(signIn)signIn.hidden=true"));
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

test("OAuth callback stores the ticket, hides sign-in and enables training",()=>{
 const callback=html.slice(html.indexOf("function completeOAuthLaunch()"),html.indexOf("completeOAuthLaunch();"));
 assert.ok(callback.includes('sessionStorage.setItem("sherlockCloudLaunchTicketV1",ticket)'));
 assert.ok(callback.includes('sessionStorage.getItem("sherlockCloudLaunchTicketV1")'));
 assert.ok(callback.includes("Your GitHub sign-in is still valid in this tab."));
 assert.ok(callback.includes("if(signIn)signIn.hidden=true"));
 assert.ok(callback.includes('if(startButton){startButton.textContent="Start training ↗";startButton.disabled=false;}'));
 assert.ok(html.includes("window.history.replaceState(null,document.title,window.location.pathname+window.location.search)"));
});
test("OAuth redirect ticket is captured before the main application starts",()=>{
 const script=html.match(/<script id="cloud-launch-capture">([\s\S]*?)<\/script>/);assert.ok(script);
 const values={},callbacks={},elements={
  cloudSignInAction:{hidden:false,textContent:"Sign in with GitHub ↗",disabled:false},
  cloudSignedInState:{hidden:true},
  cloudStartAction:{hidden:true,textContent:"Start training",disabled:true},
  cloudControlNote:{textContent:""}
 };
 const storage={getItem(k){return values[k]||null;},setItem(k,v){values[k]=String(v);},removeItem(k){delete values[k];}};
 const window={location:{hash:"#sherlock_launch_ticket=early-ticket",pathname:"/Sherlock-AI/",search:""},history:{replaceState(){}},sessionStorage:storage};
 const document={readyState:"loading",addEventListener(type,fn){callbacks[type]=fn;},getElementById(id){return elements[id]||null;}};
 vm.runInNewContext(script[1],{document,window,URLSearchParams,Number,String,Math,Array,JSON,Date,URLSearchParams,CustomEvent:function(){}});
 assert.equal(values.sherlockCloudLaunchTicketV1,"early-ticket");
 assert.ok(Number(values.sherlockCloudLaunchTicketExpiryV1)>Date.now());
 assert.equal(typeof callbacks.DOMContentLoaded,"function");
 callbacks.DOMContentLoaded();
 assert.equal(elements.cloudSignInAction.hidden,true);
 assert.equal(elements.cloudSignedInState.hidden,false);
 assert.equal(elements.cloudStartAction.disabled,false);
 assert.match(elements.cloudControlNote.textContent,/press Start training/i);
});
test("Cloud launch separates GitHub sign-in from training dispatch",()=>{
 assert.ok(!html.includes('id="cloudSignInAction" type="button"'));
 assert.ok(html.includes('id="cloudSignedInState"'));
 assert.ok(html.includes('id="cloudStartAction"'));
 assert.ok(html.includes('const API="https://sherlock-ai-launcher.onrender.com"'));
 assert.ok(html.includes('"/api/training/dispatch"'));
 assert.ok(html.includes("sherlockCloudLaunchTicketV1"));
 assert.ok(!html.includes("sherlockCloudLaunchPlanV1"));
 assert.ok(html.includes("v0.25.14"));
});


test("Training controls keep the primary action prominent and disabled copy readable",()=>{
 assert.ok(html.includes(".duration-actions #cloudStartAction{order:-1;width:100%;min-height:56px"));
 assert.ok(!html.includes("cloudCopyDuration"));
 assert.ok(html.includes(".duration-launcher{display:grid;gap:12px"));
 assert.ok(html.includes("background:linear-gradient(135deg,#168b78,#086b5f)"));
});
test("Signed-in state deterministically suppresses the GitHub sign-in control",()=>{
 assert.ok(html.includes(".cloud-control-grid.is-signed-in #cloudSignInAction{display:none!important}"));
 assert.ok(html.includes('classList.toggle("is-signed-in",!!value)'));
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
test("Start training submits in-page without navigating away",()=>{
 const clickHandler=html.slice(html.indexOf('document.addEventListener("click",async event=>{'),html.indexOf('window.dispatchEvent(new CustomEvent("sherlock-cloud-run-accepted"))'));
 const startHandler=clickHandler.slice(clickHandler.indexOf('const hr=String(get("cloudDurationHours")?.value??"").trim()'));
 assert.ok(clickHandler.includes('event.preventDefault();event.stopImmediatePropagation();'));
 assert.ok(startHandler.includes('window.fetch(API+"/api/training/dispatch"'));
 assert.ok(!startHandler.includes("window.location.assign"));
 assert.ok(!startHandler.includes("window.open("));
 assert.ok(html.includes('id="cloudStartAction" type="button">Start training</button>'));
});

test("GitHub sign-in control is available before OAuth and replaced by signed-in status",()=>{
 assert.ok(html.includes('<button class="cloud-action" id="cloudSignInAction" type="button">Sign in with GitHub ↗</button>'));
 assert.ok(html.includes('<span class="cloud-action" id="cloudSignedInState" role="status" hidden>✓ Signed in</span>'));
 assert.ok(html.includes('if(signIn)signIn.hidden=true'));
 assert.ok(html.includes('if(signedState)signedState.hidden=false'));
 assert.ok(html.includes('Sign in with GitHub first. After successful sign-in'));
});
