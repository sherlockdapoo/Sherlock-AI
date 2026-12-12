const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const html = fs.readFileSync(require("node:path").join(__dirname, "..", "index.html"), "utf8");

test("Cloud Training is the default home and local trainer remains reachable as a fallback", () => {
  const nav = html.match(/<nav class="tabs"[\s\S]*?<\/nav>/)?.[0] || "";
  assert.match(nav, /id="cloudTab"[^>]*aria-selected="true"/);
  assert.ok(nav.indexOf('id="cloudTab"') < nav.indexOf('id="chatTab"'));
  assert.doesNotMatch(nav, /id="neuralTab"/);
  assert.match(html, /<section class="panel active cloud-panel" id="cloudPanel"/);
  assert.match(html, /id="neuralPanel"[^>]*hidden/);
  assert.match(html, /id="legacyNeuralLink"/);
  assert.match(html, /<button class="tab" id="neuralTab"[^>]*hidden>/);
  assert.match(html, /id="cloudStartAction"/);
  assert.match(html, /id="cloudManageAction"/);
});

test("Cloud dashboard includes loss, validation and throughput reporting", () => {
  for (const id of ["cloudLossChart", "cloudSpeedChart", "cloudTrainLoss", "cloudValLoss", "cloudAccuracy", "cloudBestAccuracy", "cloudReportHistory", "cloudRuntimeProfile", "cloudProfileMeta"]) {
    assert.match(html, new RegExp('id="' + id + '"'));
  }
  assert.match(html, /setInterval\(refresh,5000\)/);
  assert.match(html, /lastReportsPoll>=10000/);
  assert.match(html, /id=gt\./);
  assert.match(html, /lastReportId/);
  assert.match(html, /sherlock_cloud_training_reports/);
  assert.match(html, /sherlock_cloud_training_status/);
  assert.match(html, /runtime_profile/);
  assert.match(html, /comparable_diagnostics/);
  assert.match(html, /Worker Bottleneck Profile/);
  assert.match(html, /v0\.23\.16/);
});

test("Main application JavaScript parses after the cloud dashboard integration", () => {
  const scripts = [...html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g)].map(m => m[1]).filter(s => s.trim());
  assert.ok(scripts.length >= 1);
  for (const source of scripts) new vm.Script(source);
});
