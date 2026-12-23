# Online Memory Reliability Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add measurable, transactional, and replay-aware online memory writes without replacing the current Engram update path.

**Architecture:** Keep Engram parameter updates as the write mechanism, but wrap them with a lightweight explicit JSONL memory store. Each `/memorize` call becomes a transaction: extract facts, detect conflicts, snapshot Engram state, run pre/post probes, commit facts and replay examples on success, or rollback on failure.

**Tech Stack:** Python stdlib JSONL utilities, existing PyTorch Engram state dict helpers, current `infer_engram_qwen.py` CLI, current `srt_engram_qwen.py` Phase 2 loop.

---

### Task 1: Memory Store

**Files:**
- Create: `src/memory/online_memory.py`
- Create: `src/memory/__init__.py`
- Test: `tests/test_online_memory.py`

**Steps:**
1. Implement `MemoryStore` with JSONL append/read, active fact filtering, subject extraction, conflict lookup, and replay candidate selection.
2. Implement deterministic probe generation from explicit QA text or subject/fact text.
3. Add tests for subject extraction, conflict detection, append/read round trip, and replay selection.

### Task 2: Transactional Infer Integration

**Files:**
- Modify: `src/scripts/infer_engram_qwen.py`

**Steps:**
1. Add CLI flags for memory store path, eval enablement, commit threshold, replay sample count, and rollback behavior.
2. Snapshot Engram weights before `/memorize`.
3. Run pre-write probes, train on new facts plus replay facts, run post-write probes.
4. Commit accepted facts to `memory_store.jsonl` and failed facts to replay metadata, or restore the snapshot on failed eval.

### Task 3: Replay Pool

**Files:**
- Modify: `src/scripts/infer_engram_qwen.py`
- Modify: `src/memory/online_memory.py`

**Steps:**
1. Build replay samples from active, recent, conflicting, and failed facts.
2. Keep replay bounded and deterministic.
3. Feed replay facts into `update_engram_with_texts` alongside new facts.

### Task 4: Fixed Teacher Snapshot For SD-Zero

**Files:**
- Modify: `src/scripts/srt_engram_qwen.py`

**Steps:**
1. Add `--fixed_teacher_snapshot` flag.
2. Capture Engram state before Phase 2 training.
3. For teacher forward, temporarily load teacher state, compute no-grad logits, then restore student state.
4. Preserve existing live-teacher behavior by default.

### Task 5: Verification

**Files:**
- Test: `tests/test_online_memory.py`

**Steps:**
1. Run the unit tests for memory store utilities.
2. Run AST syntax parsing over `src`.
3. Do not run model loading or training because local Qwen weights/GPU paths are environment-specific.
