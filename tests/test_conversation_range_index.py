import importlib.util
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "build_conversation_range_index.py"
SPEC = importlib.util.spec_from_file_location("range_index", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ConversationRangeIndexTests(unittest.TestCase):
    def test_record_offsets_preserve_utf8_and_complete_turns(self):
        payload = "user: hello 🌍\nsherlock: hi there\n\nuser: how are you?\nsherlock: well, thanks\n\n".encode()
        records = MODULE.split_records(payload, "train-0001.txt")
        self.assertEqual(len(records), 2)
        self.assertEqual([payload[offset:offset + length].decode() for offset, length in records], [
            "user: hello 🌍\nsherlock: hi there\n\n",
            "user: how are you?\nsherlock: well, thanks\n\n",
        ])

    def test_range_blocks_are_record_aligned_and_bounded(self):
        records = [(0, 30), (30, 25), (55, 40), (95, 15)]
        blocks = MODULE.make_range_blocks(records, 60, "train-0001.txt")
        self.assertEqual(blocks, [
            {"start": 0, "end": 55, "records": [0, 1]},
            {"start": 55, "end": 95, "records": [2]},
            {"start": 95, "end": 110, "records": [3]},
        ])
        for block in blocks:
            self.assertLessEqual(block["end"] - block["start"], 60)

    def test_oversized_single_record_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "above range limit"):
            MODULE.make_range_blocks([(0, 100)], 64, "train-0001.txt")

    def test_invalid_turn_structure_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "invalid sherlock turn"):
            MODULE.split_records(b"user: hello\nsherlock wrong\n\n", "train-0001.txt")


if __name__ == "__main__":
    unittest.main(verbosity=2)
