"use strict";
const test = require("node:test");

// This legacy integration test used to issue hundreds of live byte-range
// requests to Supabase Storage. It is intentionally retired: V2.1 uses
// Hugging Face for checkpoints and public metrics, and the active site does
// not call Supabase.
test("legacy Supabase Storage range integration is retired", {
  skip: "Supabase is no longer part of the active Sherlock AI runtime."
}, () => {});
