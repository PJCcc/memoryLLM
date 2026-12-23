import hashlib
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Tuple


ACTIVE_STATUS = "active"
DEPRECATED_STATUS = "deprecated"
FAILED_PROBE_STATUS = "failed_probe"


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).lower()


def stable_id(*parts: str) -> str:
    h = hashlib.sha1()
    for part in parts:
        h.update(normalize_text(part).encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()[:16]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def extract_explicit_qa(text: str) -> Tuple[Optional[str], Optional[str]]:
    s = (text or "").strip()
    if not s:
        return None, None

    m = re.search(r"\bQ\s*:\s*(.+?)\s+\bA\s*:\s*(.+)$", s, flags=re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip(), m.group(2).strip()

    if "||" in s:
        q, a = s.split("||", 1)
        q = q.strip()
        a = a.strip()
        if q and a:
            return q, a

    m = re.search(r"问题\s*[:：]\s*(.+?)\s*(?:\n|；|;)+\s*答案\s*[:：]\s*(.+)$", s, re.DOTALL)
    if m:
        return m.group(1).strip(), m.group(2).strip()

    return None, None


def extract_subject(text: str, max_len: int = 40) -> str:
    """Best-effort subject extraction for coarse conflict grouping."""
    s = normalize_text(text)
    q, a = extract_explicit_qa(text)
    if q and a:
        s = normalize_text(q)

    s = re.sub(r"^(问题|事实|q)\s*[:：]\s*", "", s, flags=re.IGNORECASE)
    patterns = [
        r"^(.+?)(?:是|为|属于|支持|提供|用于|旨在|可以|能够|拥有|包含|由|发布|推出|位于|成立)",
        r"^(.+?)(?:的|:|：)",
        r"^([a-z0-9_.\- ]{2,})\b",
    ]
    for pattern in patterns:
        m = re.search(pattern, s, flags=re.IGNORECASE)
        if not m:
            continue
        subject = m.group(1).strip(" \t\r\n，,。.;；:：")
        if subject:
            return subject[:max_len]

    fallback = re.split(r"[\s，,。.;；!?！？]", s, maxsplit=1)[0].strip()
    return fallback[:max_len] if fallback else "unknown"


def build_default_probes(fact: str, max_probes: int = 2) -> Tuple[List[str], str]:
    q, a = extract_explicit_qa(fact)
    if q and a:
        return [q][:max_probes], a

    subject = extract_subject(fact)
    probes = []
    if subject and subject != "unknown":
        probes.append(f"{subject}是什么？")
        probes.append(f"关于{subject}，你知道什么？")
    else:
        probes.append(f"请复述这条事实：{fact}")
    return probes[:max_probes], fact


@dataclass
class MemoryStore:
    path: str

    def ensure_parent(self):
        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, exist_ok=True)

    def load_records(self) -> List[Dict]:
        if not self.path or not os.path.exists(self.path):
            return []
        records = []
        with open(self.path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                raw = line.strip()
                if not raw:
                    continue
                try:
                    record = json.loads(raw)
                except json.JSONDecodeError:
                    record = {
                        "id": stable_id(self.path, str(line_no), raw),
                        "status": FAILED_PROBE_STATUS,
                        "fact": raw,
                        "subject": extract_subject(raw),
                        "source": "corrupt_jsonl_line",
                        "created_at": utc_now_iso(),
                    }
                records.append(record)
        return records

    def append_record(self, record: Dict):
        self.ensure_parent()
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            f.write("\n")

    def write_records(self, records: List[Dict]):
        self.ensure_parent()
        tmp_path = f"{self.path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
                f.write("\n")
        os.replace(tmp_path, self.path)

    def active_records(self) -> List[Dict]:
        return [r for r in self.load_records() if r.get("status", ACTIVE_STATUS) == ACTIVE_STATUS]

    def failed_records(self) -> List[Dict]:
        return [r for r in self.load_records() if r.get("status") == FAILED_PROBE_STATUS]

    def find_conflicts(self, fact: str, subject: Optional[str] = None) -> List[Dict]:
        subject_key = normalize_text(subject or extract_subject(fact))
        fact_key = normalize_text(fact)
        conflicts = []
        for record in self.active_records():
            same_subject = normalize_text(record.get("subject", "")) == subject_key
            different_fact = normalize_text(record.get("fact", "")) != fact_key
            if same_subject and different_fact:
                conflicts.append(record)
        return conflicts

    def deprecate_records(self, record_ids: Iterable[str], *, reason: str) -> int:
        ids = {rid for rid in record_ids if rid}
        if not ids:
            return 0

        records = self.load_records()
        changed = 0
        now = utc_now_iso()
        for record in records:
            if record.get("id") not in ids:
                continue
            if record.get("status", ACTIVE_STATUS) != ACTIVE_STATUS:
                continue
            record["status"] = DEPRECATED_STATUS
            record["deprecated_at"] = now
            record["deprecated_reason"] = reason
            changed += 1

        if changed:
            self.write_records(records)
        return changed

    def build_record(
        self,
        fact: str,
        *,
        source: str = "interactive",
        confidence: float = 1.0,
        status: str = ACTIVE_STATUS,
        probes: Optional[List[str]] = None,
        expected: Optional[str] = None,
        conflicts: Optional[List[Dict]] = None,
        eval_result: Optional[Dict] = None,
    ) -> Dict:
        subject = extract_subject(fact)
        default_probes, default_expected = build_default_probes(fact)
        conflict_ids = [c.get("id") for c in (conflicts or []) if c.get("id")]
        return {
            "id": stable_id(subject, fact, source),
            "fact": fact,
            "subject": subject,
            "status": status,
            "source": source,
            "confidence": float(confidence),
            "created_at": utc_now_iso(),
            "version": 1 + len(conflict_ids),
            "conflict_ids": conflict_ids,
            "probes": probes or default_probes,
            "expected": expected or default_expected,
            "eval": eval_result or {},
        }

    def add_fact(
        self,
        fact: str,
        *,
        source: str = "interactive",
        confidence: float = 1.0,
        status: str = ACTIVE_STATUS,
        probes: Optional[List[str]] = None,
        expected: Optional[str] = None,
        conflicts: Optional[List[Dict]] = None,
        eval_result: Optional[Dict] = None,
    ) -> Dict:
        record = self.build_record(
            fact,
            source=source,
            confidence=confidence,
            status=status,
            probes=probes,
            expected=expected,
            conflicts=conflicts,
            eval_result=eval_result,
        )
        self.append_record(record)
        return record

    def select_replay_facts(
        self,
        *,
        subjects: Optional[Iterable[str]] = None,
        recent_k: int = 4,
        conflict_k: int = 4,
        failed_k: int = 2,
    ) -> List[str]:
        subjects_norm = {normalize_text(s) for s in (subjects or []) if s}
        selected: List[str] = []
        seen = set()

        def add_fact(record: Dict):
            fact = record.get("fact", "")
            key = normalize_text(fact)
            if fact and key not in seen:
                seen.add(key)
                selected.append(fact)

        active = self.active_records()
        if conflict_k > 0 and subjects_norm:
            for record in reversed(active):
                if normalize_text(record.get("subject", "")) in subjects_norm:
                    add_fact(record)
                    if len(selected) >= conflict_k:
                        break

        recent_added = 0
        for record in reversed(active):
            if recent_added >= max(recent_k, 0):
                break
            before = len(selected)
            add_fact(record)
            if len(selected) > before:
                recent_added += 1

        failed_added = 0
        for record in reversed(self.failed_records()):
            if failed_added >= max(failed_k, 0):
                break
            before = len(selected)
            add_fact(record)
            if len(selected) > before:
                failed_added += 1

        return selected
