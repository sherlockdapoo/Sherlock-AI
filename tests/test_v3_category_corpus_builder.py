import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "v3" / "build_v3_category_corpus.py"
SPEC = importlib.util.spec_from_file_location("v3_builder", SCRIPT)
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)

class V3CorpusBuilderTests(unittest.TestCase):
    def test_all_external_sources_are_pinned_and_have_declared_licences(self):
        self.assertEqual(set(builder.SOURCES), {
            "meta_math", "gsm8k", "ai2_arc", "commonsense_qa", "babi_nli", "mbpp", "apps"
        })
        for repo, revision, licence in builder.SOURCES.values():
            self.assertRegex(repo, r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
            self.assertRegex(revision, r"^[0-9a-f]{40}$")
            self.assertTrue(licence.strip())

    def test_normalisation_and_deterministic_validation_bucket(self):
        self.assertEqual(builder.normalise("  Hello, WORLD!  "), "hello world")
        self.assertEqual(builder.normalise("What is 2 plus 2?"), "what is 2 plus 2")
        self.assertEqual(builder.stable_bucket("same-question"), builder.stable_bucket("same-question"))
        self.assertNotEqual(builder.stable_bucket("question-a"), builder.stable_bucket("question-b"))

    def test_writer_deduplicates_across_splits_and_records_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            original = builder.OUT
            builder.OUT = Path(temporary)
            try:
                writer = builder.CategoryWriter("math")
                writer.add("train", "What is 2 plus 2?", "4", "fixture", "1", "MIT")
                writer.add("validation", "What is 2 plus 2?", "Four", "fixture", "2", "MIT")
                writer.add("train", "Contact me at person@example.com", "Reply", "fixture", "3", "MIT")
                result = writer.finish()
                self.assertEqual(result["train_examples"], 1)
                self.assertEqual(result["validation_examples"], 0)
                self.assertEqual(result["audit"]["duplicate_or_empty_prompt"], 1)
                self.assertEqual(result["audit"]["possible_pii_or_link"], 1)
                shard = result["shards"]["train"][0]
                self.assertEqual(len(shard["sha256"]), 64)
                self.assertEqual(len(shard["provenance_sha256"]), 64)
                self.assertGreater(shard["provenance_bytes"], 0)
                provenance = (Path(temporary) / shard["provenance"]).read_text(encoding="utf-8")
                record = json.loads(provenance)
                self.assertEqual(record["category"], "math")
                self.assertEqual(record["split"], "train")
                self.assertEqual(record["license"], "MIT")
            finally:
                builder.OUT = original


    def test_conversation_provenance_checks_pinned_source_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "provenance.jsonl"
            path.write_text(json.dumps({
                "row": 0, "source": "oasst1", "dataset": "OpenAssistant/oasst1",
                "license": "Apache-2.0", "source_split": "train", "source_id": "row-0"
            }) + "\n", encoding="utf-8")
            sources = {"oasst1": {
                "dataset": "OpenAssistant/oasst1", "license": "Apache-2.0",
                "revision": "immutable-revision"
            }}
            rows = builder.read_conversation_provenance(path, 1, sources)
            self.assertEqual(rows[0]["source"], "oasst1")
            sources["oasst1"]["revision"] = ""
            with self.assertRaises(RuntimeError):
                builder.read_conversation_provenance(path, 1, sources)

    def test_apps_rows_are_added_to_coding_with_pinned_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            original_out = builder.OUT
            original_load_rows = builder.load_rows
            builder.OUT = Path(temporary)
            builder.load_rows = lambda repo, config, split, revision: iter([{
                "problem_id": 42,
                "question": "Write a function that adds two integers.",
                "solutions": '["def add(a, b):\\n    return a + b"]',
                "difficulty": "introductory",
                "url": "https://example.invalid/problem/42",
                "starter_code": ""
            }]) if repo == "codeparrot/apps" else iter([])
            try:
                writer = builder.CategoryWriter("coding")
                builder.build_coding(writer)
                result = writer.finish()
                self.assertEqual(result["train_examples"] + result["validation_examples"], 1)
                split = "train" if result["train_examples"] else "validation"
                shard = result["shards"][split][0]
                record = json.loads((Path(temporary) / shard["provenance"]).read_text(encoding="utf-8"))
                self.assertEqual(record["dataset"], "codeparrot/apps")
                self.assertEqual(record["license"], "MIT")
                self.assertEqual(record["upstream_revision"], builder.SOURCES["apps"][1])
                self.assertEqual(record["upstream_split"], "train")
            finally:
                builder.OUT = original_out
                builder.load_rows = original_load_rows

    def test_unsuitable_examples_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            original = builder.OUT
            builder.OUT = Path(temporary)
            try:
                writer = builder.CategoryWriter("fixture")
                writer.add("train", "Explain a weapon attack", "A response", "fixture", "1", "MIT")
                result = writer.finish()
                self.assertEqual(result["train_examples"], 0)
                self.assertEqual(result["audit"]["unsuitable_content"], 1)
            finally:
                builder.OUT = original

if __name__ == "__main__":
    unittest.main()
