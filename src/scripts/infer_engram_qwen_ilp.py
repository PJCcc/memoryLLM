"""
EngramQwen ILP-Aware Inference Script

Extends infer_engram_qwen.py with Incomplete Learning Phenomenon (ILP) mitigation
strategies from ACL 2026 "Why Supervised Fine-Tuning Fails to Learn".

The /memorize phase uses Engram as an online alternative to CPT (Continued Pre-Training):
  1. Knowledge State Probing: detect if the model already knows the content (skip redundant updates)
  2. Conflict Detection: identify high-confidence errors that resist SFT correction
  3. Dynamic Resampling: monitor per-fact loss and upweight forgotten ones (left-side forgetting)
  4. Progressive Step Scheduling: allocate more gradient updates to harder/unknown facts
  5. Conflict-Aware Bucketing: separate conflicting facts into different training phases
"""

import os
import sys
import json
import math
import random
import argparse
from contextlib import nullcontext
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoConfig, AutoTokenizer

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from model.engram import EngramConfig
from model.engram_qwen import EngramQwenForCausalLM, set_skip_engram, set_memory_update_enabled
from memory.online_memory import (
    ACTIVE_STATUS,
    FAILED_PROBE_STATUS,
    MemoryStore,
    build_default_probes,
    extract_subject,
    normalize_text,
)

# Reuse utilities from the base script
from scripts.infer_engram_qwen import (
    parse_int_list,
    build_messages,
    load_memorize_texts,
    build_continue_pretrain_inputs,
    get_engram_state_dict,
    snapshot_engram_state,
    restore_engram_state,
    save_engram_weights,
    prepare_trainable_engram_params,
    load_engram_weights,
    load_model_and_tokenizer,
    _split_memorize_payload,
    get_lr,
    _token_set_for_ctx,
    _jaccard,
    _grad_norm,
    _clear_optimizer_momentum,
    _compact_for_match,
    _probe_score,
    run_memory_probe_eval,
    _print_probe_summary,
    _build_memory_records,
    generate_answer,
)


# ---------------------------------------------------------------------------
# ILP Diagnostic Data Structures
# ---------------------------------------------------------------------------


@dataclass
class FactDiagnostic:
    """Per-fact ILP diagnostic state."""
    fact: str
    index: int
    # Knowledge state probing results
    base_knows: bool = False            # base model already knows this
    base_confidence: float = 0.0        # model's confidence on correct answer
    conflict_detected: bool = False     # high-confidence error on a different answer
    conflict_confidence: float = 0.0    # confidence of the wrong answer
    # Training dynamics
    initial_loss: float = float("inf")
    current_loss: float = float("inf")
    best_loss: float = float("inf")
    steps_trained: int = 0
    # ILP classification
    ilp_type: str = "unknown"           # unknown/knowledge_gap/conflict/insufficient/learned
    # Scheduling weight (higher = needs more training)
    priority: float = 1.0
    # Bucket assignment for conflict isolation
    bucket_id: int = 0


@dataclass
class ILPMetrics:
    """Aggregated ILP metrics for the memorize session."""
    total_facts: int = 0
    already_known: int = 0
    conflicts_detected: int = 0
    knowledge_gaps: int = 0
    insufficient_training: int = 0
    successfully_learned: int = 0
    resampling_triggers: int = 0
    total_steps: int = 0


# ---------------------------------------------------------------------------
# ILP Strategy 1: Knowledge State Probing
# ---------------------------------------------------------------------------


def probe_knowledge_state(
    model, tokenizer, device, args, facts: List[str]
) -> List[FactDiagnostic]:
    """Probe the model to determine what it already knows (pre-memorize).

    For each fact, generates an answer via the model and checks if it matches.
    This is analogous to the paper's P_exist(x) binary indicator.
    """
    diagnostics = []
    model.eval()

    prev_max_tokens = args.max_new_tokens
    args.max_new_tokens = min(args.max_new_tokens, getattr(args, "ilp_probe_max_tokens", 128))

    try:
        for i, fact in enumerate(facts):
            diag = FactDiagnostic(fact=fact, index=i)
            probes, expected = build_default_probes(fact, max_probes=1)

            if probes and expected:
                answer = generate_answer(
                    model, tokenizer, device, args,
                    [{"role": "user", "content": probes[0]}],
                )
                score = _probe_score(answer, expected)
                diag.base_confidence = score
                diag.base_knows = score >= args.ilp_knowledge_threshold

                if diag.base_knows:
                    diag.ilp_type = "learned"
                    diag.priority = args.ilp_known_priority
                else:
                    # Check if model has a high-confidence *wrong* answer
                    # by measuring how confidently it answered something different
                    if score < 0.2 and len(answer.strip()) > 5:
                        diag.conflict_detected = True
                        diag.conflict_confidence = 1.0 - score
                        diag.ilp_type = "conflict"
                        diag.priority = args.ilp_conflict_priority
                    else:
                        diag.ilp_type = "knowledge_gap"
                        diag.priority = args.ilp_gap_priority

            diagnostics.append(diag)
    finally:
        args.max_new_tokens = prev_max_tokens

    return diagnostics


# ---------------------------------------------------------------------------
# ILP Strategy 2: Conflict-Aware Bucketing
# ---------------------------------------------------------------------------


def assign_conflict_buckets(
    diagnostics: List[FactDiagnostic], num_buckets: int = 2
) -> List[List[int]]:
    """Assign facts to buckets such that conflicting facts are separated.

    Facts with the same subject but different content should not appear in
    the same training batch. This prevents gradient cancellation.
    """
    subject_groups: Dict[str, List[int]] = {}
    for diag in diagnostics:
        subject = extract_subject(diag.fact)
        if subject not in subject_groups:
            subject_groups[subject] = []
        subject_groups[subject].append(diag.index)

    # Distribute same-subject facts across different buckets
    buckets: List[List[int]] = [[] for _ in range(num_buckets)]
    for subject, indices in subject_groups.items():
        if len(indices) <= 1:
            # No conflict risk, assign to least-loaded bucket
            target = min(range(num_buckets), key=lambda b: len(buckets[b]))
            buckets[target].extend(indices)
            for idx in indices:
                diagnostics[idx].bucket_id = target
        else:
            # Spread across buckets to isolate potential conflicts
            for i, idx in enumerate(indices):
                target = i % num_buckets
                buckets[target].append(idx)
                diagnostics[idx].bucket_id = target

    # Remove empty buckets
    buckets = [b for b in buckets if b]
    if not buckets:
        buckets = [list(range(len(diagnostics)))]

    return buckets


# ---------------------------------------------------------------------------
# ILP Strategy 3: Dynamic Resampling (Left-Side Forgetting Mitigation)
# ---------------------------------------------------------------------------


def compute_resampling_weights(
    diagnostics: List[FactDiagnostic],
    drop_threshold: float = 0.1,
) -> List[float]:
    """Compute per-fact sampling weights based on loss degradation.

    Facts whose loss has increased (left-side forgetting) get higher weight.
    Analogous to Algorithm 4 in the ILP paper.
    """
    weights = []
    for diag in diagnostics:
        if diag.best_loss < float("inf") and diag.current_loss > diag.best_loss:
            # Loss degraded: this fact is being forgotten
            degradation = (diag.current_loss - diag.best_loss) / max(diag.best_loss, 1e-6)
            if degradation > drop_threshold:
                weights.append(diag.priority * (1.0 + degradation))
            else:
                weights.append(diag.priority)
        else:
            weights.append(diag.priority)
    return weights


def weighted_sample_indices(
    weights: List[float], batch_size: int, exclude_indices: Optional[set] = None
) -> List[int]:
    """Sample indices proportional to weights."""
    if exclude_indices is None:
        exclude_indices = set()

    valid = [(i, w) for i, w in enumerate(weights) if i not in exclude_indices and w > 0]
    if not valid:
        return []

    indices, ws = zip(*valid)
    total = sum(ws)
    probs = [w / total for w in ws]

    k = min(batch_size, len(indices))
    # Weighted sampling without replacement
    sampled = []
    remaining = list(zip(indices, probs))
    for _ in range(k):
        if not remaining:
            break
        r = random.random()
        cumulative = 0.0
        chosen_idx = remaining[-1][0]
        for j, (idx, p) in enumerate(remaining):
            cumulative += p
            if r <= cumulative:
                chosen_idx = idx
                remaining.pop(j)
                # Renormalize
                total_p = sum(p for _, p in remaining)
                if total_p > 0:
                    remaining = [(i, p / total_p) for i, p in remaining]
                break
        sampled.append(chosen_idx)

    return sampled


# ---------------------------------------------------------------------------
# ILP Strategy 4: Progressive Step Scheduling
# ---------------------------------------------------------------------------


def compute_adaptive_steps(
    diagnostics: List[FactDiagnostic],
    base_steps: int,
    min_steps: int,
    max_steps: int,
) -> int:
    """Compute total training steps based on fact difficulty distribution.

    The paper's Algorithm 5: start with minimal epochs, increase until
    validation performance saturates. Here we estimate up-front based on
    diagnostic difficulty.
    """
    if not diagnostics:
        return base_steps

    # Count facts by type
    n_gaps = sum(1 for d in diagnostics if d.ilp_type == "knowledge_gap")
    n_conflicts = sum(1 for d in diagnostics if d.ilp_type == "conflict")
    n_known = sum(1 for d in diagnostics if d.ilp_type == "learned")
    n_total = len(diagnostics)

    # More unknowns / conflicts → more steps needed
    difficulty_ratio = (n_gaps + n_conflicts * 1.5) / max(n_total, 1)
    adaptive_steps = int(base_steps * (1.0 + difficulty_ratio))

    return max(min_steps, min(adaptive_steps, max_steps))


# ---------------------------------------------------------------------------
# ILP-Enhanced Memorize Core: Engram as Online CPT
# ---------------------------------------------------------------------------


def update_engram_ilp(
    model,
    samples: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: str,
    args,
    trainable_params: List[torch.nn.Parameter],
    diagnostics: List[FactDiagnostic],
    *,
    raw_texts: Optional[List[str]] = None,
) -> Tuple["EngramQwenForCausalLM", ILPMetrics]:
    """ILP-aware Engram update loop.

    Implements all five ILP mitigation strategies in a unified online training loop:
    1. Skip already-known facts (reduced priority)
    2. Conflict-aware bucketing (train conflicting facts in separate phases)
    3. Dynamic resampling (upweight facts showing loss degradation)
    4. Progressive steps (adaptive total budget based on difficulty)
    5. Per-fact loss monitoring for early stop / continued training
    """
    metrics = ILPMetrics(total_facts=len(diagnostics))
    metrics.already_known = sum(1 for d in diagnostics if d.ilp_type == "learned")
    metrics.conflicts_detected = sum(1 for d in diagnostics if d.ilp_type == "conflict")
    metrics.knowledge_gaps = sum(1 for d in diagnostics if d.ilp_type == "knowledge_gap")

    if not samples:
        return model, metrics

    prev_skip_flag = args.skip_engram
    set_skip_engram(False)
    prev_mem_write = False
    try:
        set_memory_update_enabled(True)
        prev_mem_write = True
    except Exception:
        prev_mem_write = False

    model.train()

    try:
        dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
        autocast_ctx = (
            nullcontext() if "cuda" not in device
            else torch.cuda.amp.autocast(dtype=dtype)
        )
        scaler = torch.cuda.amp.GradScaler(
            enabled=("cuda" in device and args.dtype == "float16")
        )

        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
            betas=(args.adam_beta1, args.adam_beta2),
        )

        # Compute adaptive total steps via ILP progressive scheduling
        total_steps = compute_adaptive_steps(
            diagnostics,
            base_steps=args.steps,
            min_steps=args.min_steps,
            max_steps=args.max_steps if args.max_steps else args.auto_stop_default_max_steps,
        )

        # Conflict-aware bucketing
        buckets = assign_conflict_buckets(diagnostics, num_buckets=args.ilp_num_buckets)
        steps_per_bucket = max(total_steps // len(buckets), args.min_steps)

        # Replay buffer
        replay_buf: deque = deque(maxlen=args.replay_buffer_size)
        surprise_ema = None
        loss_ema = None

        # Dynamic resampling state
        resampling_interval = args.ilp_resample_interval
        last_resample_step = 0

        # Context switch detection
        last_ctx_sig = None
        ctx_decay_steps_left = 0

        global_step = 0
        auto_stop = bool(args.auto_stop)
        no_improve = 0

        for bucket_phase, bucket_indices in enumerate(buckets):
            if not bucket_indices:
                continue

            bucket_samples = [(samples[i], diagnostics[i]) for i in bucket_indices if i < len(samples)]
            if not bucket_samples:
                continue

            if len(buckets) > 1:
                print(
                    f"[ILP] bucket {bucket_phase + 1}/{len(buckets)}: "
                    f"{len(bucket_samples)} facts, steps={steps_per_bucket}"
                )

            bucket_step = 0
            while bucket_step < steps_per_bucket and global_step < total_steps:
                # Dynamic resampling: recompute weights periodically
                if (global_step - last_resample_step) >= resampling_interval and global_step > 0:
                    weights = compute_resampling_weights(
                        [d for _, d in bucket_samples],
                        drop_threshold=args.ilp_resample_drop_threshold,
                    )
                    # Check if any fact is being forgotten
                    n_upweighted = sum(1 for w, (_, d) in zip(weights, bucket_samples) if w > d.priority)
                    if n_upweighted > 0:
                        metrics.resampling_triggers += 1
                        if args.ilp_verbose:
                            print(
                                f"[ILP] resample triggered at step {global_step}: "
                                f"{n_upweighted} facts upweighted"
                            )
                    last_resample_step = global_step
                else:
                    weights = [d.priority for _, d in bucket_samples]

                # Select sample based on weighted priority
                total_w = sum(weights)
                if total_w <= 0:
                    idx_in_bucket = bucket_step % len(bucket_samples)
                else:
                    probs = [w / total_w for w in weights]
                    idx_in_bucket = random.choices(range(len(bucket_samples)), weights=probs, k=1)[0]

                (input_ids, attention_mask, labels), diag = bucket_samples[idx_in_bucket]
                raw = raw_texts[diag.index] if raw_texts and diag.index < len(raw_texts) else None

                # Context switch detection
                if args.enable_context_switch and raw is not None:
                    cur_sig = _token_set_for_ctx(raw, args._tokenizer_for_ctx)
                    if last_ctx_sig is not None:
                        sim = _jaccard(last_ctx_sig, cur_sig)
                        if sim < args.ctx_switch_sim_threshold:
                            if args.ctx_reset_momentum:
                                _clear_optimizer_momentum(optimizer)
                            ctx_decay_steps_left = args.ctx_weight_decay_steps
                    last_ctx_sig = cur_sig

                # Weight decay scheduling
                wd = args.ctx_weight_decay if ctx_decay_steps_left > 0 else args.weight_decay
                if ctx_decay_steps_left > 0:
                    ctx_decay_steps_left -= 1
                for pg in optimizer.param_groups:
                    pg["weight_decay"] = wd

                # Cosine LR with surprise scaling
                base_lr = get_lr(global_step + 1, total_steps, args.learning_rate)

                # Forward + backward
                optimizer.zero_grad(set_to_none=True)
                with autocast_ctx:
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        use_cache=False,
                    )
                    loss = outputs.loss

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)

                # Surprise-driven LR
                s = _grad_norm(trainable_params)
                if surprise_ema is None:
                    surprise_ema = s
                else:
                    surprise_ema = (
                        args.surprise_ema_beta * surprise_ema
                        + (1.0 - args.surprise_ema_beta) * s
                    )

                ratio = s / max(surprise_ema, 1e-12)
                if args.enable_surprise_lr:
                    lr_mult = min(
                        args.surprise_lr_mult_max,
                        max(args.surprise_lr_mult_min, ratio ** args.surprise_lr_power),
                    )
                else:
                    lr_mult = 1.0

                lr = base_lr * lr_mult
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
                scaler.step(optimizer)
                scaler.update()

                # Update per-fact diagnostics
                cur_loss = float(loss.item())
                diag.current_loss = cur_loss
                diag.steps_trained += 1
                if diag.initial_loss == float("inf"):
                    diag.initial_loss = cur_loss
                if cur_loss < diag.best_loss:
                    diag.best_loss = cur_loss

                # Replay buffer
                if args.enable_replay:
                    replay_buf.append((input_ids, attention_mask, labels))

                # Surprise-triggered replay
                replay_triggered = False
                if (
                    args.enable_replay
                    and len(replay_buf) >= args.replay_min_size
                    and (
                        ratio >= args.replay_surprise_ratio
                        or (args.replay_surprise_abs > 0 and s >= args.replay_surprise_abs)
                    )
                ):
                    replay_triggered = True
                    for _ in range(args.replay_k):
                        r_input_ids, r_attention_mask, r_labels = random.choice(tuple(replay_buf))
                        optimizer.zero_grad(set_to_none=True)
                        with autocast_ctx:
                            r_out = model(
                                input_ids=r_input_ids,
                                attention_mask=r_attention_mask,
                                labels=r_labels,
                                use_cache=False,
                            )
                        scaler.scale(r_out.loss).backward()
                        scaler.unscale_(optimizer)
                        for pg in optimizer.param_groups:
                            pg["lr"] = lr * args.replay_lr_mult
                        torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
                        scaler.step(optimizer)
                        scaler.update()

                # Loss EMA & auto-stop
                if loss_ema is None:
                    loss_ema = cur_loss
                else:
                    loss_ema = args.loss_ema_beta * loss_ema + (1.0 - args.loss_ema_beta) * cur_loss

                stop_reason = None
                if auto_stop and global_step >= args.min_steps:
                    if args.stop_loss > 0 and loss_ema <= args.stop_loss:
                        stop_reason = f"loss_ema<=stop_loss ({loss_ema:.6f}<={args.stop_loss})"
                    if stop_reason is None and args.stop_surprise_ratio > 0 and ratio <= args.stop_surprise_ratio:
                        no_improve += 1
                        if no_improve >= args.stop_patience:
                            stop_reason = f"ratio stable for {args.stop_patience} steps"
                    else:
                        no_improve = 0

                # Logging
                if (global_step + 1) % args.log_interval == 0 or stop_reason:
                    print(
                        "step={}/{} bucket={}/{} loss={:.6f} ema={:.6f} lr={:.3e} "
                        "surprise={:.3f} type={} replay={}{}".format(
                            global_step + 1,
                            total_steps,
                            bucket_phase + 1,
                            len(buckets),
                            cur_loss,
                            float(loss_ema),
                            float(lr),
                            float(ratio),
                            diag.ilp_type,
                            "Y" if replay_triggered else "N",
                            f" STOP[{stop_reason}]" if stop_reason else "",
                        )
                    )

                if stop_reason:
                    break

                global_step += 1
                bucket_step += 1

            if stop_reason:
                break

        metrics.total_steps = global_step
        metrics.successfully_learned = sum(
            1 for d in diagnostics
            if d.best_loss < d.initial_loss * 0.5 or d.ilp_type == "learned"
        )

    finally:
        model.eval()
        if prev_mem_write:
            try:
                set_memory_update_enabled(False)
            except Exception:
                pass
        set_skip_engram(prev_skip_flag)

    return model, metrics


# ---------------------------------------------------------------------------
# ILP-Enhanced Memory Transaction
# ---------------------------------------------------------------------------


def run_ilp_memory_transaction(
    model, tokenizer, device, args, trainable_params, facts: List[str]
) -> Tuple["EngramQwenForCausalLM", bool, ILPMetrics]:
    """Run a full ILP-aware memory transaction.

    Pipeline:
    1. Knowledge state probing (classify facts)
    2. Build training samples with priority weighting
    3. Conflict-aware bucketed training with dynamic resampling
    4. Post-training validation & rollback if failed
    """
    facts = [f.strip() for f in facts if isinstance(f, str) and f.strip()]
    empty_metrics = ILPMetrics()
    if not facts:
        print("[ILP] 未提取到可训练的知识点，跳过。")
        return model, False, empty_metrics

    # --- Phase 1: Knowledge State Probing ---
    print(f"[ILP] Phase 1: Knowledge state probing for {len(facts)} facts...")
    diagnostics = probe_knowledge_state(model, tokenizer, device, args, facts)

    # Report probing results
    n_known = sum(1 for d in diagnostics if d.ilp_type == "learned")
    n_conflict = sum(1 for d in diagnostics if d.ilp_type == "conflict")
    n_gap = sum(1 for d in diagnostics if d.ilp_type == "knowledge_gap")
    print(
        f"[ILP] Probing results: known={n_known}, conflicts={n_conflict}, "
        f"gaps={n_gap}, total={len(facts)}"
    )

    # Filter out facts the model already knows well (unless forced)
    trainable_diagnostics = diagnostics
    if args.ilp_skip_known:
        trainable_diagnostics = [d for d in diagnostics if d.ilp_type != "learned"]
        if len(trainable_diagnostics) < len(diagnostics):
            print(
                f"[ILP] Skipping {len(diagnostics) - len(trainable_diagnostics)} already-known facts"
            )

    if not trainable_diagnostics:
        print("[ILP] All facts already known. No training needed.")
        return model, True, ILPMetrics(
            total_facts=len(facts),
            already_known=n_known,
            successfully_learned=n_known,
        )

    # --- Phase 2: Build samples & memory records ---
    store = MemoryStore(args.memory_store_path)
    records, _ = _build_memory_records(store, facts, args)

    # Replay from memory store
    subjects = [r.get("subject") for r in records]
    replay_facts = store.select_replay_facts(
        subjects=subjects,
        recent_k=args.memory_replay_recent_k,
        conflict_k=args.memory_replay_conflict_k,
        failed_k=args.memory_replay_failed_k,
    )

    all_train_facts = [d.fact for d in trainable_diagnostics]
    if replay_facts:
        # Add replay facts with lower priority
        for rf in replay_facts:
            replay_diag = FactDiagnostic(
                fact=rf,
                index=len(trainable_diagnostics),
                ilp_type="replay",
                priority=args.ilp_replay_priority,
            )
            trainable_diagnostics.append(replay_diag)
            all_train_facts.append(rf)
        print(f"[ILP] Added {len(replay_facts)} replay facts from memory store")

    # Build token samples
    samples = [
        build_continue_pretrain_inputs(tokenizer, fact, args.max_input_tokens, device)
        for fact in all_train_facts
    ]

    # Pre-eval
    pre_eval = {"pass_rate": 0.0, "total": 0, "passed": 0, "items": []}
    if not args.disable_memory_eval:
        pre_eval = run_memory_probe_eval(model, tokenizer, device, args, records, phase="pre")
        _print_probe_summary("[ILP] pre", pre_eval)

    # Snapshot for rollback
    snapshot = (
        snapshot_engram_state(model)
        if args.memory_rollback_on_fail and not args.disable_memory_eval
        else None
    )

    # --- Phase 3: ILP-Aware Training ---
    print(f"[ILP] Phase 3: ILP-aware Engram training ({len(samples)} samples)...")
    model, metrics = update_engram_ilp(
        model,
        samples,
        device,
        args,
        trainable_params,
        trainable_diagnostics,
        raw_texts=all_train_facts,
    )

    # --- Phase 4: Post-eval & Commit/Rollback ---
    post_eval = {"pass_rate": 1.0, "total": 0, "passed": 0, "items": []}
    if not args.disable_memory_eval:
        post_eval = run_memory_probe_eval(model, tokenizer, device, args, records, phase="post")
        _print_probe_summary("[ILP] post", post_eval)

    passed = args.disable_memory_eval or post_eval["pass_rate"] >= args.memory_commit_threshold
    if not passed and snapshot is not None:
        restore_engram_state(model, snapshot)
        model.eval()
        print(
            "[ILP] rollback: post pass_rate {:.2f} < threshold {:.2f}".format(
                post_eval["pass_rate"], args.memory_commit_threshold,
            )
        )

    # Commit to memory store
    status = ACTIVE_STATUS if passed else FAILED_PROBE_STATUS
    eval_result = {"pre": pre_eval, "post": post_eval, "committed": passed, "ilp_metrics": {
        "total_steps": metrics.total_steps,
        "already_known": metrics.already_known,
        "conflicts_detected": metrics.conflicts_detected,
        "knowledge_gaps": metrics.knowledge_gaps,
        "resampling_triggers": metrics.resampling_triggers,
    }}
    committed_records = []
    for record in records:
        conflicts = store.find_conflicts(record["fact"])
        committed_records.append(
            store.add_fact(
                record["fact"],
                source=record.get("source", args.memory_source),
                confidence=record.get("confidence", args.memory_confidence),
                status=status,
                probes=record.get("probes"),
                expected=record.get("expected"),
                conflicts=conflicts,
                eval_result=eval_result,
            )
        )

    if passed and args.memory_deprecate_conflicts:
        conflict_ids = []
        committed_ids = {r.get("id") for r in committed_records}
        for record in committed_records:
            conflict_ids.extend(
                rid for rid in record.get("conflict_ids", [])
                if rid and rid not in committed_ids
            )
        changed = store.deprecate_records(conflict_ids, reason="replaced_by_new_memory")
        if changed:
            print(f"[ILP] deprecated conflicting records: {changed}")

    if passed and args.auto_save_on_memorize:
        save_path = args.engram_weight_path if args.engram_weight_path else args.save_name
        save_engram_weights(model, save_path)
        print(f"[ILP] 已保存 engram 权重到: {save_path}")

    # Summary
    print(
        "[ILP] Transaction {}: steps={}, learned={}/{}, resample_triggers={}".format(
            "committed" if passed else "failed",
            metrics.total_steps,
            metrics.successfully_learned,
            metrics.total_facts,
            metrics.resampling_triggers,
        )
    )

    return model, passed, metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="EngramQwen ILP-Aware 推理脚本（Engram 作为 CPT 的在线替代）"
    )
    # --- Model args (same as base) ---
    parser.add_argument("--model_name_or_path", type=str, default="/app/weights/Qwen3-4B")
    parser.add_argument("--tokenizer_path", type=str, default="/app/weights/Qwen3-4B")
    parser.add_argument("--engram_weight_path", type=str, default="/app/memoryLLM/checkpoints/qwen4b_engram")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "bfloat16"])
    parser.add_argument("--attn_implementation", type=str, default="flash_attention_2",
                        choices=["eager", "sdpa", "flash_attention_2"])
    parser.add_argument("--engram_vocab_size", type=str, default="20000,2000")
    parser.add_argument("--engram_layer_ids", type=str, default="0,1,3,5,7,9,11,13")
    parser.add_argument("--n_head_per_ngram", type=int, default=2)
    parser.add_argument("--skip_engram", action="store_true")
    parser.add_argument("--system_prompt", type=str, default="")
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--history_turns", type=int, default=4)
    parser.add_argument("--max_input_tokens", type=int, default=2048)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--memorize_text", type=str, default="")
    parser.add_argument("--memorize_file", type=str, default="memorize_file.txt")

    # --- Memory governance ---
    parser.add_argument("--memory_store_path", type=str, default="memory_store.jsonl")
    parser.add_argument("--memory_source", type=str, default="interactive")
    parser.add_argument("--memory_confidence", type=float, default=1.0)
    parser.add_argument("--disable_memory_eval", action="store_true")
    parser.add_argument("--memory_probe_max", type=int, default=2)
    parser.add_argument("--memory_eval_max_new_tokens", type=int, default=128)
    parser.add_argument("--memory_probe_score_threshold", type=float, default=0.35)
    parser.add_argument("--memory_commit_threshold", type=float, default=0.5)
    parser.add_argument("--memory_rollback_on_fail", action="store_true", default=True)
    parser.add_argument("--no_memory_rollback_on_fail", dest="memory_rollback_on_fail", action="store_false")
    parser.add_argument("--memory_replay_recent_k", type=int, default=4)
    parser.add_argument("--memory_replay_conflict_k", type=int, default=4)
    parser.add_argument("--memory_replay_failed_k", type=int, default=2)
    parser.add_argument("--memory_deprecate_conflicts", action="store_true", default=True)
    parser.add_argument("--no_memory_deprecate_conflicts", dest="memory_deprecate_conflicts", action="store_false")

    # --- Training control ---
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--auto_stop", action="store_true")
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--auto_stop_default_max_steps", type=int, default=10000)
    parser.add_argument("--min_steps", type=int, default=200)
    parser.add_argument("--stop_loss", type=float, default=0.0)
    parser.add_argument("--stop_surprise_ratio", type=float, default=0.8)
    parser.add_argument("--stop_patience", type=int, default=20)
    parser.add_argument("--loss_ema_beta", type=float, default=0.98)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--auto_save_on_memorize", action="store_true")
    parser.add_argument("--save_name", type=str, default="engram_updated.pth")

    # --- Surprise-driven ---
    parser.add_argument("--enable_surprise_lr", action="store_true")
    parser.add_argument("--surprise_ema_beta", type=float, default=0.98)
    parser.add_argument("--surprise_lr_power", type=float, default=1.0)
    parser.add_argument("--surprise_lr_mult_min", type=float, default=0.5)
    parser.add_argument("--surprise_lr_mult_max", type=float, default=2.0)

    # --- Context switch ---
    parser.add_argument("--enable_context_switch", action="store_true")
    parser.add_argument("--ctx_switch_sim_threshold", type=float, default=0.08)
    parser.add_argument("--ctx_reset_momentum", action="store_false")
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--ctx_weight_decay", type=float, default=0.01)
    parser.add_argument("--ctx_weight_decay_steps", type=int, default=20)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)

    # --- Replay ---
    parser.add_argument("--enable_replay", action="store_true")
    parser.add_argument("--replay_buffer_size", type=int, default=128)
    parser.add_argument("--replay_min_size", type=int, default=16)
    parser.add_argument("--replay_surprise_ratio", type=float, default=1.6)
    parser.add_argument("--replay_surprise_abs", type=float, default=0.0)
    parser.add_argument("--replay_k", type=int, default=2)
    parser.add_argument("--replay_lr_mult", type=float, default=0.5)

    # --- ILP-specific args ---
    parser.add_argument("--ilp_probe_max_tokens", type=int, default=128,
                        help="Knowledge probing 阶段的最大生成 token 数")
    parser.add_argument("--ilp_knowledge_threshold", type=float, default=0.7,
                        help="probe score >= 此阈值则认为模型已掌握该知识")
    parser.add_argument("--ilp_skip_known", action="store_true", default=True,
                        help="跳过模型已掌握的知识点（降低冗余更新）")
    parser.add_argument("--no_ilp_skip_known", dest="ilp_skip_known", action="store_false")
    parser.add_argument("--ilp_known_priority", type=float, default=0.1,
                        help="已知知识的采样优先级（低）")
    parser.add_argument("--ilp_gap_priority", type=float, default=1.0,
                        help="知识盲区的采样优先级（标准）")
    parser.add_argument("--ilp_conflict_priority", type=float, default=1.5,
                        help="高置信冲突的采样优先级（高，需更多梯度矫正）")
    parser.add_argument("--ilp_replay_priority", type=float, default=0.5,
                        help="Replay 样本的采样优先级")
    parser.add_argument("--ilp_num_buckets", type=int, default=2,
                        help="冲突感知分桶数（同 subject 不同内容分到不同桶）")
    parser.add_argument("--ilp_resample_interval", type=int, default=50,
                        help="动态重采样检查间隔（步数）")
    parser.add_argument("--ilp_resample_drop_threshold", type=float, default=0.1,
                        help="loss 退化超过此比例触发上调权重")
    parser.add_argument("--ilp_verbose", action="store_true",
                        help="输出详细的 ILP 诊断日志")

    args = parser.parse_args()

    device = args.device
    model, tokenizer = load_model_and_tokenizer(args, device)
    args._tokenizer_for_ctx = tokenizer
    trainable_params = prepare_trainable_engram_params(model)

    # Startup memorization
    startup_texts = load_memorize_texts(args)
    if startup_texts:
        print(f"[ILP] 启动时加载待记忆样本数: {len(startup_texts)}")
        model, _, _ = run_ilp_memory_transaction(
            model, tokenizer, device, args, trainable_params, startup_texts,
        )

    if args.prompt:
        messages = build_messages(args.system_prompt, [], args.prompt)
        answer = generate_answer(model, tokenizer, device, args, messages)
        print(answer)
        return

    # Interactive loop
    history = []
    while True:
        query = input("用户: ").strip()
        if query.lower() in {"exit", "quit", "q"}:
            break
        if not query:
            continue

        if query.startswith("/memorize"):
            text = query[len("/memorize"):].strip()
            if not text:
                print("请在 /memorize 后输入需要记忆的文本。\n")
                continue

            print("[ILP] 开始 ILP-Aware 增量记忆...")
            clean_texts = [text]
            split_points = []
            for t in clean_texts:
                split_points.extend(_split_memorize_payload(model, tokenizer, device, args, t))
            split_points = [p.strip() for p in split_points if isinstance(p, str) and p.strip()]
            if not split_points:
                print("未提取到可训练的知识点，跳过。\n")
                continue

            model, committed, metrics = run_ilp_memory_transaction(
                model, tokenizer, device, args, trainable_params, split_points,
            )
            print(
                "[ILP] 增量记忆{}。(known={}, gaps={}, conflicts={}, steps={})\n".format(
                    "完成" if committed else "未提交",
                    metrics.already_known,
                    metrics.knowledge_gaps,
                    metrics.conflicts_detected,
                    metrics.total_steps,
                )
            )
            continue

        messages = build_messages(args.system_prompt, history, query)
        answer = generate_answer(model, tokenizer, device, args, messages)
        print(f"助手: {answer}\n")
        history.append({"role": "user", "content": query})
        history.append({"role": "assistant", "content": answer})
        if args.history_turns >= 0:
            keep_pairs = args.history_turns * 2
            if len(history) > keep_pairs:
                history = history[-keep_pairs:]


if __name__ == "__main__":
    main()
