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
