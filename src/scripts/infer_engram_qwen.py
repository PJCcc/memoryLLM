import os
import sys
import json
import argparse
from contextlib import nullcontext

import torch
from transformers import AutoConfig, AutoTokenizer
import math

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


def parse_int_list(value):
    if isinstance(value, list):
        return value
    return [int(x.strip()) for x in str(value).split(",") if x.strip()]


def build_messages(system_prompt, history, user_text):
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_text})
    return messages


def load_memorize_texts(args):
    texts = []
    if args.memorize_text.strip():
        texts.append(args.memorize_text.strip())
    if not args.memorize_file:
        return texts
    file_path = args.memorize_file
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"memorize_file 不存在: {file_path}")
    if file_path.endswith(".txt"):
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                content = line.strip()
                if content:
                    texts.append(content)
        return texts

    def append_from_obj(obj):
        if isinstance(obj, str):
            content = obj.strip()
            if content:
                texts.append(content)
            return
        if isinstance(obj, dict):
            if isinstance(obj.get("text"), str) and obj["text"].strip():
                texts.append(obj["text"].strip())
                return
            if isinstance(obj.get("content"), str) and obj["content"].strip():
                texts.append(obj["content"].strip())
                return
            convs = obj.get("conversations")
            if isinstance(convs, list):
                merged = []
                for turn in convs:
                    if isinstance(turn, dict) and isinstance(turn.get("content"), str):
                        text = turn["content"].strip()
                        if text:
                            merged.append(text)
                if merged:
                    texts.append("\n".join(merged))

    if file_path.endswith(".jsonl"):
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                append_from_obj(json.loads(raw))
        return texts

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        for item in data:
            append_from_obj(item)
    else:
        append_from_obj(data)
    return texts


def build_qa_inputs(tokenizer, user_text, assistant_text, max_input_tokens, device):
    """Build a supervised chat sample (user -> assistant) and mask labels to train ONLY assistant.

    This ensures the training template matches generation template (both use apply_chat_template).
    """
    messages_full = [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": assistant_text},
    ]

    # Full sequence (includes assistant content)
    full_str = tokenizer.apply_chat_template(messages_full, tokenize=False, add_generation_prompt=False)
    full = tokenizer(
        full_str,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    ).to(device)

    # Prefix length = template(user + generation prompt)
    prefix_str = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
    )
    prefix = tokenizer(
        prefix_str,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    ).to(device)

    input_ids = full.input_ids
    attention_mask = full.attention_mask

    # Ensure we have at least 2 tokens for some models/compilers
    if input_ids.shape[1] < 2:
        eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id
        if eos_id is None:
            eos_id = 0
        eos_token = torch.tensor([[eos_id]], device=device, dtype=input_ids.dtype)
        input_ids = torch.cat([input_ids, eos_token], dim=1)
        attention_mask = torch.cat([attention_mask, torch.ones_like(eos_token)], dim=1)

    labels = input_ids.clone()
    prefix_len = min(prefix.input_ids.shape[1], labels.shape[1])
    labels[:, :prefix_len] = -100

    return input_ids, attention_mask, labels


def build_continue_pretrain_inputs(tokenizer, text, max_input_tokens, device):
    """Build a causal LM sample for continue pretraining from raw text (non-QA)."""
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    ).to(device)

    input_ids = encoded.input_ids
    attention_mask = encoded.attention_mask

    # Ensure at least 2 tokens for stability on some kernels/models
    if input_ids.shape[1] < 2:
        eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id
        if eos_id is None:
            eos_id = 0
        eos_token = torch.tensor([[eos_id]], device=device, dtype=input_ids.dtype)
        input_ids = torch.cat([input_ids, eos_token], dim=1)
        attention_mask = torch.cat([attention_mask, torch.ones_like(eos_token)], dim=1)

    labels = input_ids.clone()
    if tokenizer.pad_token_id is not None:
        labels[input_ids == tokenizer.pad_token_id] = -100
    return input_ids, attention_mask, labels


def get_engram_state_dict(model):
    state_dict = model.state_dict()
    return {
        k: (v.half().cpu() if torch.is_floating_point(v) else v.cpu())
        for k, v in state_dict.items()
        if "engram" in k
    }


def snapshot_engram_state(model):
    state_dict = model.state_dict()
    return {
        k: v.detach().cpu().clone()
        for k, v in state_dict.items()
        if "engram" in k
    }


def restore_engram_state(model, snapshot):
    model.load_state_dict(snapshot, strict=False)


def save_engram_weights(model, save_path):
    parent_dir = os.path.dirname(save_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    torch.save(get_engram_state_dict(model), save_path)


def prepare_trainable_engram_params(model):
    for name, param in model.named_parameters():
        param.requires_grad = "engram" in name
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if len(trainable_params) == 0:
        raise RuntimeError("未找到可训练的 engram 参数。")
    return trainable_params


def load_engram_weights(model, weight_path, device):
    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"engram 权重文件不存在: {weight_path}")

    if os.path.isdir(weight_path):
        safetensors_index = os.path.join(weight_path, "model.safetensors.index.json")
        pytorch_index = os.path.join(weight_path, "pytorch_model.bin.index.json")
        safetensors_file = os.path.join(weight_path, "model.safetensors")
        pytorch_file = os.path.join(weight_path, "pytorch_model.bin")

        if os.path.exists(safetensors_index) or os.path.exists(pytorch_index):
            try:
                from transformers.modeling_utils import load_sharded_checkpoint
            except Exception as e:
                raise RuntimeError(
                    "检测到分片 checkpoint 目录，但当前 transformers 不支持 load_sharded_checkpoint。"
                ) from e

            missing, unexpected = load_sharded_checkpoint(model, weight_path, strict=False)
            return missing, unexpected, weight_path

        if os.path.exists(safetensors_file):
            weight_path = safetensors_file
        elif os.path.exists(pytorch_file):
            weight_path = pytorch_file
        else:
            raise FileNotFoundError(
                "engram 权重目录中未找到可加载的 checkpoint。"
                "期望存在 model.safetensors.index.json、pytorch_model.bin.index.json、"
                "model.safetensors 或 pytorch_model.bin。"
            )

    if weight_path.endswith(".index.json"):
        try:
            from transformers.modeling_utils import load_sharded_checkpoint
        except Exception as e:
            raise RuntimeError(
                "检测到分片 checkpoint 索引文件，但当前 transformers 不支持 load_sharded_checkpoint。"
            ) from e

        checkpoint_dir = os.path.dirname(weight_path) or "."
        missing, unexpected = load_sharded_checkpoint(model, checkpoint_dir, strict=False)
        return missing, unexpected, weight_path

    if weight_path.endswith(".safetensors"):
        try:
            from safetensors.torch import load_file
        except Exception as e:
            raise RuntimeError(
                "检测到 .safetensors 权重，但未安装/不可用 safetensors。"
                "请先安装: pip install safetensors"
            ) from e
        state_dict = load_file(weight_path, device=device)
    else:
        raw = torch.load(weight_path, map_location=device, weights_only=False)
        state_dict = raw.get("model", raw) if isinstance(raw, dict) else raw

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    return missing, unexpected, weight_path


def load_model_and_tokenizer(args, device):
    tokenizer_path = args.tokenizer_path if args.tokenizer_path else args.model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    engram_cfg = EngramConfig(
        tokenizer_name_or_path=tokenizer_path,
        engram_vocab_size=parse_int_list(args.engram_vocab_size),
        layer_ids=parse_int_list(args.engram_layer_ids),
        n_head_per_ngram=args.n_head_per_ngram,
    )

    config = AutoConfig.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    model = EngramQwenForCausalLM.from_pretrained(
        args.model_name_or_path,
        config=config,
        engram_cfg=engram_cfg,
        attn_implementation=args.attn_implementation,
        torch_dtype=torch.bfloat16 if args.dtype == "bfloat16" and "cuda" in device else None,
    ).to(device)

    if args.engram_weight_path:
        missing, unexpected, loaded_from = load_engram_weights(model, args.engram_weight_path, device)
        print(f"已加载 engram 权重: {loaded_from}")
        print(f"missing_keys={len(missing)}, unexpected_keys={len(unexpected)}")
        print(f"all missing_keys=: {missing}")

    set_skip_engram(args.skip_engram)
    model.eval()
    return model, tokenizer


def _split_memorize_payload(model, tokenizer, device, args, payload: str, *, max_points: int = 30):
    """Split a /memorize payload into concise knowledge points for continue pretraining.

    Returns: list[str]
    """
    import re

    s = (payload or "").strip()
    if not s:
        return []

    # Keep explicit QA formats but convert to a single plain knowledge point.
    m = re.search(r"\bQ\s*:\s*(.+?)\s+\bA\s*:\s*(.+)$", s, flags=re.IGNORECASE | re.DOTALL)
    if m:
        q = m.group(1).strip()
        a = m.group(2).strip()
        return [f"问题：{q}\n答案：{a}"] if (q and a) else []
    if "||" in s:
        q, a = s.split("||", 1)
        q = q.strip()
        a = a.strip()
        return [f"问题：{q}\n答案：{a}"] if (q and a) else []

    split_messages = [
        {
            "role": "system",
            "content": (
                "你是“原子知识点拆分器”，目标是拆分而不是总结。"
                "把输入文本拆成若干条“最小完整事实”，每条只表达一个事实。"
                "严格执行以下规则："
                "1) 一条知识点只能包含一个谓词/动作/判断，不能把多个事实合并到一条里；"
                "2) 遇到“并、并且、且、同时、此外、另外、旨在、用于、从…转变为…”等连接结构时，优先拆分成多条；"
                "3) 必须做“主语缺省恢复”：若分句省略主语（如“并且支持…/旨在…/可用于…”），要补回最近且最合适的明确实体主语；"
                "4) 若输入是多个句子，必须先按句建立实体与主语链，再逐句拆分；后句若出现“其/它/该产品/该框架/该模型/该团队”或主语省略，需用前文已出现的明确实体名替换；"
                "5) 若一个句子包含多个动作，拆分后每条都要补全必要上下文（时间、对象、范围），避免出现“支持长上下文”这类无主语悬空短句；"
                "6) 每条都要主语明确、可独立理解；默认优先使用具体实体名，不要用“它/其/该框架/该模型/该公司”这类代词开头；"
                "7) 保留关键术语、括号内容与引号原文，不要丢失信息；"
                "8) 不要输出解释、标题、编号。"
                f"最多输出 {max_points} 条。"
                "输出必须是 JSON 字符串数组。"
                "主语缺省恢复示例输入：Claude 4是Anthropic推出的大模型，并且支持长上下文，适用于复杂代码任务。"
                "主语缺省恢复示例输出："
                "["
                "\"Claude 4是Anthropic推出的大模型\","
                "\"Claude 4支持长上下文\","
                "\"Claude 4适用于复杂代码任务\""
                "]"
                "多句补全示例输入：OpenClaw是一个开源AI Agent框架。其核心口号是“The AI that actually does things”。旨在把大语言模型从聊天机器人转变为数字员工。此外，还支持工具调用。"
                "多句补全示例输出："
                "["
                "\"OpenClaw是一个开源AI Agent框架\","
                "\"OpenClaw的核心口号是“The AI that actually does things”\","
                "\"OpenClaw旨在把大语言模型从聊天机器人转变为数字员工\","
                "\"OpenClaw支持工具调用\""
                "]"
            ),
        },
        {
            "role": "user",
            "content": (
                "请将以下文本拆分为原子知识点，并仅返回 JSON 数组（每个元素是一条知识点文本）:\n\n"
                f"{s}"
            ),
        },
    ]

    points = []
    try:
        llm_output = generate_answer(model, tokenizer, device, args, split_messages).strip()
        print(llm_output)
        parsed = None
        try:
            parsed = json.loads(llm_output)
        except json.JSONDecodeError:
            match = re.search(r"\[[\s\S]*\]", llm_output)
            if match:
                parsed = json.loads(match.group(0))

        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, str):
                    text = item.strip()
                    if text:
                        points.append(text)
                    continue
                if isinstance(item, dict):
                    text = str(item.get("knowledge", "")).strip()
                    if text:
                        points.append(text)
    except Exception as e:
        print(f"[warn] LLM 提炼知识点失败，回退规则切分: {e}")

    # Fallback: if LLM output is empty/invalid, use simple rule-based split.
    if not points:
        candidates = re.split(r"[\n；;。!?！？]+", s)
        for c in candidates:
            text = c.strip(" \t\r\n-•")
            if text:
                points.append(text)

    # Deduplicate while preserving order and cap by max_points.
    seen = set()
    uniq_points = []
    for p in points:
        key = p.strip()
        if key and key not in seen:
            seen.add(key)
            uniq_points.append(key)
        if len(uniq_points) >= max_points:
            break

    print(uniq_points)
    return uniq_points if uniq_points else [s]


def get_lr(current_step, total_steps, lr):
    return lr*(0.1 + 0.45*(1 + math.cos(math.pi * current_step / total_steps)))

def _token_set_for_ctx(text: str, tokenizer, max_tokens: int = 256):
    """Cheap context signature: Jaccard over token-id sets.

    This avoids extra embedding models while still detecting topic shifts.
    """
    if not text:
        return set()
    ids = tokenizer(text, truncation=True, max_length=max_tokens).get("input_ids", [])
    return set(int(i) for i in ids)


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / max(union, 1)


def _grad_norm(params) -> float:
    # L2 norm over grads; robust to missing grads.
    total = 0.0
    for p in params:
        if p.grad is None:
            continue
        g = p.grad.detach()
        if g.is_sparse:
            g = g.coalesce().values()
        total += float(g.float().pow(2).sum().item())
    return math.sqrt(total)


def _clear_optimizer_momentum(optimizer: torch.optim.Optimizer):
    """Clear AdamW exp_avg/exp_avg_sq ("momentum") without changing weights."""
    for group in optimizer.param_groups:
        for p in group["params"]:
            st = optimizer.state.get(p)
            if not st:
                continue
            # Adam/AdamW buffers
            if "exp_avg" in st and torch.is_tensor(st["exp_avg"]):
                st["exp_avg"].zero_()
            if "exp_avg_sq" in st and torch.is_tensor(st["exp_avg_sq"]):
                st["exp_avg_sq"].zero_()
            if "step" in st:
                st["step"] = 0


def _compact_for_match(text: str) -> str:
    return "".join(ch for ch in normalize_text(text) if ch.isalnum() or "\u4e00" <= ch <= "\u9fff")


def _probe_score(answer: str, expected: str) -> float:
    answer_key = _compact_for_match(answer)
    expected_key = _compact_for_match(expected)
    if not expected_key:
        return 0.0
    if expected_key in answer_key:
        return 1.0
    answer_chars = set(answer_key)
    expected_chars = set(expected_key)
    if not answer_chars or not expected_chars:
        return 0.0
    return len(answer_chars & expected_chars) / max(len(expected_chars), 1)


def run_memory_probe_eval(model, tokenizer, device, args, records, *, phase: str):
    if not records:
        return {"phase": phase, "total": 0, "passed": 0, "pass_rate": 1.0, "items": []}

    items = []
    passed = 0
    total = 0
    prev_max_new_tokens = args.max_new_tokens
    try:
        args.max_new_tokens = min(args.max_new_tokens, args.memory_eval_max_new_tokens)
        for record in records:
            expected = record.get("expected") or record.get("fact", "")
            probes = record.get("probes") or build_default_probes(record.get("fact", ""))[0]
            for probe in probes[: args.memory_probe_max]:
                answer = generate_answer(
                    model,
                    tokenizer,
                    device,
                    args,
                    [{"role": "user", "content": probe}],
                )
                score = _probe_score(answer, expected)
                ok = score >= args.memory_probe_score_threshold
                passed += 1 if ok else 0
                total += 1
                items.append(
                    {
                        "fact_id": record.get("id"),
                        "question": probe,
                        "expected": expected,
                        "answer": answer,
                        "score": score,
                        "passed": ok,
                    }
                )
    finally:
        args.max_new_tokens = prev_max_new_tokens

    pass_rate = passed / max(total, 1)
    return {
        "phase": phase,
        "total": total,
        "passed": passed,
        "pass_rate": pass_rate,
        "items": items,
    }


def _print_probe_summary(prefix: str, result: dict):
    print(
        "{} probes: passed={}/{} pass_rate={:.2f}".format(
            prefix,
            int(result.get("passed", 0)),
            int(result.get("total", 0)),
            float(result.get("pass_rate", 0.0)),
        )
    )


def _build_memory_records(store: MemoryStore, facts, args):
    records = []
    all_conflicts = []
    for fact in facts:
        probes, expected = build_default_probes(fact, max_probes=args.memory_probe_max)
        conflicts = store.find_conflicts(fact)
        all_conflicts.extend(conflicts)
        records.append(
            store.build_record(
                fact,
                source=args.memory_source,
                confidence=args.memory_confidence,
                probes=probes,
                expected=expected,
                conflicts=conflicts,
            )
        )
        if conflicts:
            print(
                "[memory] conflict candidate: subject={} existing={}".format(
                    extract_subject(fact),
                    len(conflicts),
                )
            )
    return records, all_conflicts


def _build_training_samples(tokenizer, facts, max_input_tokens, device):
    return [
        build_continue_pretrain_inputs(tokenizer, fact, max_input_tokens, device)
        for fact in facts
    ]


def run_memory_transaction(model, tokenizer, device, args, trainable_params, facts):
    facts = [f.strip() for f in facts if isinstance(f, str) and f.strip()]
    if not facts:
        print("未提取到可训练的知识点，跳过。\n")
        return model, False

    store = MemoryStore(args.memory_store_path)
    records, _ = _build_memory_records(store, facts, args)
    subjects = [r.get("subject") for r in records]
    replay_facts = store.select_replay_facts(
        subjects=subjects,
        recent_k=args.memory_replay_recent_k,
        conflict_k=args.memory_replay_conflict_k,
        failed_k=args.memory_replay_failed_k,
    )

    train_facts = facts + replay_facts
    if replay_facts:
        print(f"[memory] replay facts: {len(replay_facts)}")

    pre_eval = {"pass_rate": 0.0, "total": 0, "passed": 0, "items": []}
    if not args.disable_memory_eval:
        pre_eval = run_memory_probe_eval(model, tokenizer, device, args, records, phase="pre")
        _print_probe_summary("[memory] pre", pre_eval)

    snapshot = (
        snapshot_engram_state(model)
        if args.memory_rollback_on_fail and not args.disable_memory_eval
        else None
    )
    samples = _build_training_samples(tokenizer, train_facts, args.max_input_tokens, device)
    model = update_engram_with_texts(
        model,
        samples,
        device,
        args,
        trainable_params,
        raw_texts=train_facts,
    )

    post_eval = {"pass_rate": 1.0, "total": 0, "passed": 0, "items": []}
    if not args.disable_memory_eval:
        post_eval = run_memory_probe_eval(model, tokenizer, device, args, records, phase="post")
        _print_probe_summary("[memory] post", post_eval)

    passed = args.disable_memory_eval or post_eval["pass_rate"] >= args.memory_commit_threshold
    if not passed and snapshot is not None:
        restore_engram_state(model, snapshot)
        model.eval()
        print(
            "[memory] rollback: post pass_rate {:.2f} < threshold {:.2f}".format(
                post_eval["pass_rate"],
                args.memory_commit_threshold,
            )
        )

    status = ACTIVE_STATUS if passed else FAILED_PROBE_STATUS
    eval_result = {"pre": pre_eval, "post": post_eval, "committed": passed}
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
            print(f"[memory] deprecated conflicting records: {changed}")

    if passed and args.auto_save_on_memorize:
        save_path = args.engram_weight_path if args.engram_weight_path else args.save_name
        save_engram_weights(model, save_path)
        print(f"已保存 engram 权重到: {save_path}")

    print("[memory] transaction {}".format("committed" if passed else "failed"))
    return model, passed


def update_engram_with_texts(model, samples, device, args, trainable_params, *, raw_texts=None):
    """Update Engram with (potentially) continual samples, with Surprise-driven scheduling.

    Implements:
      A) Surprise-based sample weighting / step-size scheduling
      B) Surprise-based context-switch detection -> weight decay bump + momentum reset
      C) Surprise-triggered lightweight replay

    Notes:
      - Surprise proxy = ||grad_engram|| (after backward, before clipping)
      - Context switch proxy = Jaccard similarity over token-id sets
    """
    from collections import deque
    import random

    prev_skip_flag = args.skip_engram
    # During /memorize updates we enable dynamic-memory writes.
    set_skip_engram(False)
    prev_mem_write = False
    try:
        # If Engram has dynamic memory enabled, this allows online cache updates.
        set_memory_update_enabled(True)
        prev_mem_write = True
    except Exception:
        prev_mem_write = False
    model.train()
    try:
        dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
        autocast_ctx = nullcontext() if "cuda" not in device else torch.cuda.amp.autocast(dtype=dtype)
        scaler = torch.cuda.amp.GradScaler(enabled=("cuda" in device and args.dtype == "float16"))

        # Optimizer with explicit weight decay so we can bump it on context switches
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
            betas=(args.adam_beta1, args.adam_beta2),
        )

        # Replay buffer stores pre-built samples to avoid re-tokenization
        replay_buf = deque(maxlen=args.replay_buffer_size)

        # Surprise EMA baseline for ratio-based triggers
        surprise_ema = None

        # Context signature state
        last_ctx_sig = None
        ctx_decay_steps_left = 0

        # Auto-stop / early stopping
        # IMPORTANT: when --auto_stop is enabled and --max_steps is not provided,
        # we should NOT silently fall back to --steps (which is often left at default=500).
        # Use a generous default cap to avoid premature stop.
        if args.max_steps is not None:
            max_steps = int(args.max_steps)
        else:
            max_steps = int(args.auto_stop_default_max_steps) if bool(args.auto_stop) else int(max(args.steps, 1))
        min_steps = int(args.min_steps)
        patience = int(args.stop_patience)
        no_improve = 0

        # We'll keep a running EMA of loss for stability.
        loss_ema = None

        # If user didn't enable auto-stop, behave like fixed-step training.
        auto_stop = bool(args.auto_stop)

        # For cosine schedule we need a horizon; when auto_stop, we use max_steps as horizon.
        total_steps = max_steps

        step = 0
        while step < max_steps:
            # Base cosine LR schedule (existing)
            base_lr = get_lr(step + 1, total_steps, args.learning_rate)

            # Choose current sample (round-robin) + optional raw text for ctx signature
            idx = step % len(samples)
            input_ids, attention_mask, labels = samples[idx]
            raw = None
            if isinstance(raw_texts, list) and idx < len(raw_texts):
                raw = raw_texts[idx]

            # ---- B) context switch detection (cheap, before update) ----
            if args.enable_context_switch and raw is not None:
                cur_sig = _token_set_for_ctx(raw, args._tokenizer_for_ctx)
                if last_ctx_sig is not None:
                    sim = _jaccard(last_ctx_sig, cur_sig)
                    if sim < args.ctx_switch_sim_threshold:
                        # Topic switched: reset momentum & temporarily bump weight decay
                        if args.ctx_reset_momentum:
                            _clear_optimizer_momentum(optimizer)
                        ctx_decay_steps_left = args.ctx_weight_decay_steps
                last_ctx_sig = cur_sig

            # Determine temporary weight decay
            if ctx_decay_steps_left > 0:
                wd = args.ctx_weight_decay
                ctx_decay_steps_left -= 1
            else:
                wd = args.weight_decay
            for pg in optimizer.param_groups:
                pg["weight_decay"] = wd

            # ---- A) main update with Surprise-driven LR scaling ----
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

            # Surprise proxy before clipping
            s = _grad_norm(trainable_params)
            if surprise_ema is None:
                surprise_ema = s
            else:
                surprise_ema = args.surprise_ema_beta * surprise_ema + (1.0 - args.surprise_ema_beta) * s

            ratio = s / max(surprise_ema, 1e-12)
            # LR multiplier: smooth, clamped
            lr_mult = min(args.surprise_lr_mult_max, max(args.surprise_lr_mult_min, ratio ** args.surprise_lr_power))
            lr = base_lr * (lr_mult if args.enable_surprise_lr else 1.0)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            # Now clip and step
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            # Add to replay buffer after a successful step
            if args.enable_replay:
                replay_buf.append((input_ids, attention_mask, labels))

            # ---- C) Surprise-triggered replay (extra small steps) ----
            replay_triggered = False
            if args.enable_replay and len(replay_buf) >= args.replay_min_size:
                # Trigger if ratio exceeds threshold (or absolute s threshold if provided)
                if ratio >= args.replay_surprise_ratio or (args.replay_surprise_abs > 0 and s >= args.replay_surprise_abs):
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
                            r_loss = r_out.loss
                        scaler.scale(r_loss).backward()
                        scaler.unscale_(optimizer)
                        # replay uses smaller lr to reduce drift
                        for pg in optimizer.param_groups:
                            pg["lr"] = lr * args.replay_lr_mult
                        torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
                        scaler.step(optimizer)
                        scaler.update()

            # Update loss EMA & check stop conditions
            cur_loss = float(loss.item())
            if loss_ema is None:
                loss_ema = cur_loss
            else:
                loss_ema = args.loss_ema_beta * loss_ema + (1.0 - args.loss_ema_beta) * cur_loss

            stop_reason = None
            if auto_stop and (step + 1) >= min_steps:
                # Condition 1: loss low enough
                if args.stop_loss > 0 and loss_ema <= args.stop_loss:
                    stop_reason = f"loss_ema<=stop_loss ({loss_ema:.6f}<={args.stop_loss})"
                # Condition 2: surprise ratio low enough (meaning grads are calm)
                if stop_reason is None and args.stop_surprise_ratio > 0 and ratio <= args.stop_surprise_ratio:
                    no_improve += 1
                    if no_improve >= patience:
                        stop_reason = (
                            f"ratio<=stop_surprise_ratio for {patience} steps "
                            f"(ratio={ratio:.3f}, thr={args.stop_surprise_ratio})"
                        )
                else:
                    # reset patience counter if ratio not low (or loss stop already triggered)
                    no_improve = 0

            if (step + 1) % args.log_interval == 0 or step == max_steps - 1 or (stop_reason is not None):
                print(
                    "step={}/{} loss={:.6f} loss_ema={:.6f} base_lr={:.3e} lr={:.3e} lr_mult={:.3f} "
                    "wd={:.3e} surprise={:.3e} ema={:.3e} ratio={:.3f} replay={}{}".format(
                        step + 1,
                        max_steps,
                        cur_loss,
                        float(loss_ema),
                        float(base_lr),
                        float(lr),
                        float(lr_mult),
                        float(wd),
                        float(s),
                        float(surprise_ema),
                        float(ratio),
                        "Y" if replay_triggered else "N",
                        f" STOP[{stop_reason}]" if stop_reason else "",
                    )
                )

            if stop_reason is not None:
                break

            step += 1
    finally:
        model.eval()
        # Disable dynamic-memory writes after memorize finishes.
        if prev_mem_write:
            try:
                set_memory_update_enabled(False)
            except Exception:
                pass
        set_skip_engram(prev_skip_flag)
    return model


def generate_answer(model, tokenizer, device, args, messages):
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=args.max_input_tokens,
    ).to(device)
    generation_kwargs = {
        "input_ids": inputs.input_ids,
        "attention_mask": inputs.attention_mask,
        "max_new_tokens": args.max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        # Engram hashing depends on the full token sequence. Disable KV cache so
        # every decode step still sees complete `input_ids` instead of only the
        # latest token.
        "use_cache": False,
        # "repetition_penalty": args.repetition_penalty,
    }
    if args.temperature > 0:
        generation_kwargs.update(
            {
                "do_sample": True,
                "temperature": args.temperature,
                "top_p": args.top_p,
            }
        )
    else:
        generation_kwargs.update({"do_sample": False, "temperature": None, "top_p": None, "top_k": None})

    with torch.no_grad():
        output_ids = model.generate(**generation_kwargs)

    new_tokens = output_ids[0][inputs.input_ids.shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description="EngramQwen 交互脚本（推理 + /memorize 增量知识更新）")
    parser.add_argument("--model_name_or_path", type=str, default="/app/weights/Qwen3-4B")
    parser.add_argument("--tokenizer_path", type=str, default="/app/weights/Qwen3-4B")
    parser.add_argument("--engram_weight_path", type=str, default="/app/memoryLLM/checkpoints/qwen4b_engram")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "bfloat16"])
    parser.add_argument("--attn_implementation", type=str, default="flash_attention_2", choices=["eager", "sdpa", "flash_attention_2"])
    parser.add_argument("--engram_vocab_size", type=str, default="20000,2000")
    parser.add_argument("--engram_layer_ids", type=str, default="0,1,3,5,7,9,11,13")
    parser.add_argument("--n_head_per_ngram", type=int, default=2)
    parser.add_argument("--skip_engram", action="store_true", help="若设置则跳过 engram 注入")
    parser.add_argument("--system_prompt", type=str, default="")
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--history_turns", type=int, default=4)
    parser.add_argument("--max_input_tokens", type=int, default=2048)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    # parser.add_argument("--repetition_penalty", type=float, default=1.05)
    parser.add_argument("--memorize_text", type=str, default="")
    parser.add_argument("--memorize_file", type=str, default="memorize_file.txt")
    # Explicit memory governance
    parser.add_argument("--memory_store_path", type=str, default="memory_store.jsonl")
    parser.add_argument("--memory_source", type=str, default="interactive")
    parser.add_argument("--memory_confidence", type=float, default=1.0)
    parser.add_argument("--disable_memory_eval", action="store_true", help="关闭写入前后 probe 评估")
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
    # Training control
    parser.add_argument("--steps", type=int, default=500, help="固定训练步数（当未启用 --auto_stop 时使用）")
    parser.add_argument("--auto_stop", action="store_true", help="启用自停止：满足 loss/surprise 条件则提前结束")
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help=(
            "auto_stop 模式下的最大步数上限；不设置则使用 --auto_stop_default_max_steps。"
        ),
    )
    parser.add_argument(
        "--auto_stop_default_max_steps",
        type=int,
        default=10000,
        help="当启用 --auto_stop 且未显式设置 --max_steps 时使用的默认最大步数上限",
    )
    parser.add_argument("--min_steps", type=int, default=200, help="auto_stop 模式下至少训练这么多步")
    parser.add_argument("--stop_loss", type=float, default=0.0, help="loss_ema 低于该阈值则停止；0 表示禁用")
    parser.add_argument("--stop_surprise_ratio", type=float, default=0.8, help="ratio(s/ema) 低于该阈值连续多步则停止；0 表示禁用")
    parser.add_argument("--stop_patience", type=int, default=20, help="surprise_ratio 停止条件的连续步数")
    parser.add_argument("--loss_ema_beta", type=float, default=0.98, help="loss EMA 平滑系数")

    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--auto_save_on_memorize", action="store_true")
    parser.add_argument("--save_name", type=str, default="engram_updated.pth")

    # --- Surprise-driven continual update knobs ---
    parser.add_argument("--enable_surprise_lr", action="store_true", help="A) Surprise驱动的LR缩放")
    parser.add_argument("--surprise_ema_beta", type=float, default=0.98, help="Surprise EMA 平滑系数")
    parser.add_argument("--surprise_lr_power", type=float, default=1.0, help="lr_mult = clamp((s/ema)^power)")
    parser.add_argument("--surprise_lr_mult_min", type=float, default=0.5)
    parser.add_argument("--surprise_lr_mult_max", type=float, default=2.0)

    parser.add_argument("--enable_context_switch", action="store_true", help="B) 启用上下文切换检测")
    parser.add_argument("--ctx_switch_sim_threshold", type=float, default=0.08, help="Jaccard相似度低于该阈值视为切换")
    parser.add_argument("--ctx_reset_momentum", action="store_false", help="切换时清空Adam动量")
    parser.add_argument("--weight_decay", type=float, default=0.0, help="默认AdamW weight_decay")
    parser.add_argument("--ctx_weight_decay", type=float, default=0.01, help="切换后临时提高的weight_decay")
    parser.add_argument("--ctx_weight_decay_steps", type=int, default=20, help="weight_decay bump 持续步数")
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)

    parser.add_argument("--enable_replay", action="store_true", help="C) Surprise触发replay")
    parser.add_argument("--replay_buffer_size", type=int, default=128)
    parser.add_argument("--replay_min_size", type=int, default=16)
    parser.add_argument("--replay_surprise_ratio", type=float, default=1.6, help="(s/ema)超过该阈值触发")
    parser.add_argument("--replay_surprise_abs", type=float, default=0.0, help="绝对surprise阈值(可选)，0表示不用")
    parser.add_argument("--replay_k", type=int, default=2, help="每次触发额外回放步数")
    parser.add_argument("--replay_lr_mult", type=float, default=0.5, help="replay时lr=当前lr*该系数")

    args = parser.parse_args()

    device = args.device
    model, tokenizer = load_model_and_tokenizer(args, device)
    # expose tokenizer for context-switch signature (no extra model needed)
    args._tokenizer_for_ctx = tokenizer
    trainable_params = prepare_trainable_engram_params(model)

    startup_texts = load_memorize_texts(args)
    if len(startup_texts) > 0:
        print(f"启动时加载待记忆样本数: {len(startup_texts)}")
        model, _ = run_memory_transaction(
            model,
            tokenizer,
            device,
            args,
            trainable_params,
            startup_texts,
        )

    if args.prompt:
        messages = build_messages(args.system_prompt, [], args.prompt)
        answer = generate_answer(model, tokenizer, device, args, messages)
        print(answer)
        return

    history = []
    while True:
        query = input("用户: ").strip()
        if query.lower() in {"exit", "quit", "q"}:
            break
        if not query:
            continue
        if query.startswith("/memorize"):
            text = query[len("/memorize") :].strip()
            if not text:
                print("请在 /memorize 后输入需要记忆的文本。\n")
                continue
            print("开始增量记忆...")

            clean_texts = [text]

            split_points = []
            for t in clean_texts:
                split_points.extend(_split_memorize_payload(model, tokenizer, device, args, t))
            split_points = [p.strip() for p in split_points if isinstance(p, str) and p.strip()]
            if not split_points:
                print("未提取到可训练的知识点，跳过。\n")
                continue

            model, committed = run_memory_transaction(
                model,
                tokenizer,
                device,
                args,
                trainable_params,
                split_points,
            )
            print("增量记忆{}。\n".format("完成" if committed else "未提交"))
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
