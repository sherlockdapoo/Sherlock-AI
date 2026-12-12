import importlib.util, sys, types, unittest
from collections import Counter
from pathlib import Path

d = types.ModuleType("datasets"); d.load_dataset = lambda *a, **k: None
sys.modules.setdefault("datasets", d)
p = Path(__file__).resolve().parents[1] / "scripts" / "build_conversation_corpus_v2.py"
spec = importlib.util.spec_from_file_location("corpus_v2", p)
mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)

class CorpusV2Tests(unittest.TestCase):
    def test_math_and_private_data_filtered(self):
        self.assertEqual(mod.reject("Can you calculate this?", "Sure"), "math_content")
        self.assertEqual(mod.reject("Email me at person@example.com", "Okay"), "possible_personal_data_or_link")
        self.assertEqual(mod.reject("Hello", "Visit https://example.com"), "possible_personal_data_or_link")
        self.assertEqual(mod.reject("Can we talk about sexual content?", "No."), "unsuitable_content")
        self.assertEqual(mod.reject("Where can I buy a weapon?", "I cannot help."), "unsuitable_content")
        self.assertEqual(mod.reject("Do you drink alcohol?", "Sometimes."), "unsuitable_content")
        self.assertEqual(mod.reject("I want to die", "I am worried."), "unsuitable_content")
        self.assertEqual(mod.reject("I was attacked yesterday.", "That sounds frightening."), "unsuitable_content")

    def test_normal_human_dialogue_kept(self):
        self.assertIsNone(mod.reject("How was your weekend?", "It was relaxing, thanks for asking."))

    def test_conversation_split_is_stable(self):
        self.assertEqual(mod.conversation_split("meeting-123"), mod.conversation_split("meeting-123"))

    def test_turn_pairing_keeps_context(self):
        audit = Counter()
        turns = [
            {"speaker": "USER", "text": "Hi, how are you?"},
            {"speaker": "USER", "text": "How was your day?"},
            {"speaker": "ASSISTANT", "text": "It was good, thanks."},
            {"speaker": "USER", "text": "What did you do?"},
        ]
        rows = mod.pairs_from_turns(turns, "sample", "sample/source", "CC-BY-4.0", "c1", "train", audit)
        self.assertEqual(len(rows), 2)
        self.assertIn("Hi, how are you? How was your day?", rows[0]["prompt"])
        self.assertEqual(rows[0]["response"], "It was good, thanks.")

    def test_taskmaster_speaker_id_field(self):
        audit = Counter()
        turns = [{"speaker_id":"USER","text":"Hello, are you there?"},{"speaker_id":"ASSISTANT","text":"Yes, I am here."}]
        rows = mod.pairs_from_turns(turns, "taskmaster", "source", "CC-BY-4.0", "c2", "train", audit)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["response"], "Yes, I am here.")

    def test_candidate_reservoir_bounds_memory_and_counts_all_candidates(self):
        reservoir = mod.CandidateReservoir({"cap_train": 2, "cap_validation": 1}, multiplier=1)
        audit = Counter()
        rows = []
        for index in range(20):
            split = "validation" if index % 5 == 0 else "train"
            rows.append({"source":"sample","dataset":"sample/source","license":"CC-BY-4.0",
                         "source_split":"train","split":split,"conversation_id":str(index),
                         "prompt":"How are you doing today number "+str(index)+"?",
                         "response":"I am doing well, thank you."})
        reservoir.add_many(rows)
        self.assertEqual(reservoir.total, 20)
        self.assertLessEqual(len(reservoir), 3)
        self.assertEqual(sum(row["split"] == "train" for row in reservoir.items()), 2)
        self.assertEqual(sum(row["split"] == "validation" for row in reservoir.items()), 1)

    def test_claire_speaker_line_parser(self):
        transcript = "[speaker001:] Hello there.\n[speaker002:] Hi, how are you?"
        lines = [mod.SPEAKER_LINE.match(line) for line in transcript.splitlines()]
        self.assertTrue(all(lines))
        self.assertEqual(lines[0].group(2), "Hello there.")

if __name__ == "__main__":
    unittest.main(verbosity=2)
