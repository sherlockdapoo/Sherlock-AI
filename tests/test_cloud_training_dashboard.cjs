const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const html = fs.readFileSync(require("node:path").join(__dirname, "..", "index.html"), "utf8");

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
  assert.ok(html.includes("v0.25.0"));
  assert.ok(html.includes("id=\"cloudDurationHours\""));
  assert.ok(html.includes("id=\"cloudDurationMinutes\""));
  assert.ok(html.includes("type=\"number\" inputmode=\"numeric\""));
  assert.ok(html.includes("function parseTrainingDuration(hoursValue,minutesValue)"));
  assert.ok(html.includes("id=\"cloudOpenDurationWorkflow\""));
});

test("Main application JavaScript parses after the cloud dashboard integration", () => {
  const scripts = [...html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g)].map(m => m[1]).filter(s => s.trim());
  assert.ok(scripts.length >= 1);
  for (const source of scripts) new vm.Script(source);
});
