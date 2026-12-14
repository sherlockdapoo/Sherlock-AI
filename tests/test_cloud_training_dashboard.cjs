const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const html = fs.readFileSync(require("node:path").join(__dirname, "..", "index.html"), "utf8");

test("Cloud Training is the default home and Settings remains reachable", () => {
  const nav = html.match(/<nav class="tabs"[\\s\\S]*?<\\/nav>/)?.[0] || "";
  assert.match(nav, /id="cloudTab"[^>]*aria-selected="true"/);
  assert.ok(nav.indexOf('id="cloudTab"') < nav.indexOf('id="settingsTab"'));
  assert.doesNotMatch(nav, /id="neuralTab"/);
  assert.match(html, /<section class="panel active cloud-panel" id="cloudPanel"/);
  assert.match(html, /id="neuralPanel"[^>]*hidden/);
  assert.match(html, /id="legacyNeuralLink"/);
  assert.match(html, /<button class="tab" id="neuralTab"[^>]*hidden>/);
  assert.match(html, /id="cloudStartAction"/);
  assert.match(html, /id="cloudManageAction"/);
});

test("Cloud dashboard reads public Hugging Face metrics and shows diagnostics", () => {
  for (const id of ["cloudLossChart", "cloudSpeedChart", "cloudTrainLoss", "cloudValLoss", "cloudAccuracy", "cloudBestAccuracy", "cloudReportHistory", "cloudRuntimeProfile", "cloudProfileMeta"]) {
    assert.match(html, new RegExp('id="' + id + '"'));
  }
  assert.match(html, /setInterval\\(refresh,5000\\)/);
  assert.ok(html.includes("sherlock-ai-v2-1-metrics/resolve/main/metrics.json"));
  assert.ok(html.includes("sherlock-ai-cloud-metrics"));
  assert.ok(html.includes("document.history"));
  assert.doesNotMatch(html, /SUPABASE|Supabase|supabase/);
  assert.match(html, /runtime_profile/);
  assert.match(html, /comparable_diagnostics/);
  assert.match(html, /Worker Bottleneck Profile/);
  assert.ok(html.includes("v0.23.24"));
});

test("Main application JavaScript parses after the cloud dashboard integration", () => {
  const scripts = [...html.matchAll(/<script(?:\\s[^>]*)?>([\\s\\S]*?)<\\/script>/g)].map(m => m[1]).filter(s => s.trim());
  assert.ok(scripts.length >= 1);
  for (const source of scripts) new vm.Script(source);
});
