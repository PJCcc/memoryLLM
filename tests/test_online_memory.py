import json
import os
import tempfile
import unittest

from src.memory.online_memory import (
    ACTIVE_STATUS,
    DEPRECATED_STATUS,
    FAILED_PROBE_STATUS,
    MemoryStore,
    build_default_probes,
    extract_explicit_qa,
    extract_subject,
    normalize_text,
)


class OnlineMemoryTests(unittest.TestCase):
    def test_extract_explicit_qa(self):
        self.assertEqual(
            extract_explicit_qa("Q: OpenClaw supports what? A: tool calling"),
            ("OpenClaw supports what?", "tool calling"),
        )
        self.assertEqual(
            extract_explicit_qa("OpenClaw 是什么？ || 开源 AI Agent 框架"),
            ("OpenClaw 是什么？", "开源 AI Agent 框架"),
        )

    def test_subject_extraction(self):
        self.assertEqual(extract_subject("OpenClaw 是一个开源 AI Agent 框架"), "openclaw")
        self.assertEqual(extract_subject("Claude 4支持长上下文"), "claude 4")

    def test_build_default_probes_prefers_qa(self):
        probes, expected = build_default_probes("问题：OpenClaw 是什么？\n答案：开源框架")
        self.assertEqual(probes, ["OpenClaw 是什么？"])
        self.assertEqual(expected, "开源框架")

    def test_store_round_trip_and_conflicts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "memory_store.jsonl")
            store = MemoryStore(path)
            first = store.add_fact("OpenClaw 是一个开源 AI Agent 框架")
            conflicts = store.find_conflicts("OpenClaw 是一个闭源 SaaS")
            self.assertEqual([c["id"] for c in conflicts], [first["id"]])

            second = store.add_fact(
                "OpenClaw 是一个闭源 SaaS",
                conflicts=conflicts,
                status=FAILED_PROBE_STATUS,
            )
            records = store.load_records()
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0]["status"], ACTIVE_STATUS)
            self.assertEqual(records[1]["status"], FAILED_PROBE_STATUS)
            self.assertEqual(second["conflict_ids"], [first["id"]])

    def test_select_replay_facts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = MemoryStore(os.path.join(tmpdir, "memory_store.jsonl"))
            store.add_fact("Alpha 是第一个事实")
            store.add_fact("Beta 是第二个事实")
            store.add_fact("Alpha 支持额外能力")
            store.add_fact("Gamma 写入失败", status=FAILED_PROBE_STATUS)

            replay = store.select_replay_facts(
                subjects=["Alpha"],
                recent_k=1,
                conflict_k=2,
                failed_k=1,
            )
            self.assertIn("Alpha 是第一个事实", replay)
            self.assertIn("Alpha 支持额外能力", replay)
            self.assertIn("Gamma 写入失败", replay)

    def test_deprecate_records_removes_them_from_active_replay(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = MemoryStore(os.path.join(tmpdir, "memory_store.jsonl"))
            first = store.add_fact("OpenClaw 是一个开源 AI Agent 框架")
            second = store.add_fact("Beta 是第二个事实")

            changed = store.deprecate_records([first["id"]], reason="replaced_by_new_fact")
            self.assertEqual(changed, 1)

            records = store.load_records()
            self.assertEqual(records[0]["status"], DEPRECATED_STATUS)
            self.assertEqual(records[1]["status"], ACTIVE_STATUS)
            replay = store.select_replay_facts(subjects=["OpenClaw"], recent_k=4, conflict_k=4)
            self.assertNotIn(first["fact"], replay)
            self.assertIn(second["fact"], replay)

    def test_corrupt_jsonl_line_is_preserved_as_failed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "memory_store.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write("{not json}\n")
            records = MemoryStore(path).load_records()
            self.assertEqual(records[0]["status"], FAILED_PROBE_STATUS)
            self.assertEqual(normalize_text(records[0]["fact"]), "{not json}")


if __name__ == "__main__":
    unittest.main()
