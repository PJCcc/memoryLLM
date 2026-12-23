"""
EngramQwen + SD-Zero (SRT + On-policy Self-Distillation) 在线反馈学习脚本
==========================================================================

参考论文: Self-Distillation Zero (SD-Zero), arXiv:2604.12002
本脚本实现其 Phase 1 (SRT) 与 Phase 2 (On-policy Self-Distillation) 两阶段，
把"用户纠错 / 工具二元奖励 / 批量知识入库"全部转换为密集 token 级监督，并
**仅更新 Engram 参数**（主干冻结）。

通用约定
--------
reviser 提示语沿用论文 (Eq.1):
  r = 1 (correct)   -> "Let me rephrase the above solution."
  r = 0 (incorrect) -> "Wait, this response is not correct, let me start over."

reward 判定:
  - naive: 字符串归一化后的等价 / 互为子串
  - llm  : 同模型自评 (粗糙, 通过 --judge llm 启用)

Phase 1 (SRT) — 主动反馈通道, 走 `/correct` `/verify`
-----------------------------------------------------
训练目标 (cross-entropy):
  L_revision   : 条件 (x, y_init, P_r) → y_revised
  L_generation : 条件  x                → y_revised
两个样本一起塞入现有 `update_engram_with_texts`, 自动复用
Surprise-LR / context-switch / replay 调度。

reward 来源 (在线交互):
  /correct <gold>             -> 显式纠错 (r=0), target = self-revise 或 gold
  /correct <q> ||| <gold>     -> 一次性给 (q, a) 对
  /verify                     -> 显式确认 (r=1), rephrase 风格 (默认关闭, 需 --rephrase_on_correct)

Phase 2 (On-policy Self-Distillation) — 批量入库通道, 走 `/memorize`
---------------------------------------------------------------------
触发: `/memorize <text>` 时叠加 `--memorize_distill`, 流程为
  1) `_split_memorize_payload` 拆成 N 条原子事实
  2) (默认) 对每条事实做 continue-pretrain (裸事实写入)
  3) 对每条事实派生 (q, a):
       - 文本是 "问题：…\n答案：…"  -> 直接抽取
       - 否则用同模型生成探测问题 q, 把整条事实当 a
  4) 跑 SD-Zero Phase 2 自蒸馏:
       Sampling (on-policy at collection time):
         y_init    ~ π_θ(·|q)
         P_r       基于 reward(y_init, a) 选择
         y_revised ~ π_θ(·|q, y_init, P_r)
         (可选 --distill_fallback_gold: incorrect 路径未命中 a 时用 a 替换 y_revised)
       Training (max_steps 步, round-robin):
         teacher_logits = model(q, y_init, P_r, y_revised)   [no_grad]
         student_logits = model(q,                y_revised) [with grad]
         loss           = KL(p_T || p_S)  on y_revised tokens (+ 温度 T 软化)
         backward       -> 仅 engram 参数更新

设计取舍 / TODO
---------------
- 共享参数 live teacher: teacher 与 student 共享 engram 参数, teacher forward 用 no_grad,
  每步会随 student 漂移. 论文中 round 内 teacher 是固定的, 单 round 步数较少时
  (这里通常 100~500) 漂移可接受; 严格对齐需 deep-copy engram state 后 swap. **(TODO)**
- 单 round 不做 teacher 同步, 也未实现 iterative self-evolution. **(TODO)**
- on-policy 一次采集: 每个 (q, a) 在 sampling 阶段采一次 (y_init, y_revised), 训练阶段重复使用,
  与论文 round 内固定数据的做法一致.
"""
import argparse
import os
import re
import sys
from contextlib import nullcontext
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from infer_engram_qwen import (  # noqa: E402  reuse existing utilities
    build_continue_pretrain_inputs,
    build_messages,
    build_qa_inputs,
    generate_answer,
    get_lr,
    load_model_and_tokenizer,
    prepare_trainable_engram_params,
    restore_engram_state,
    save_engram_weights,
    set_memory_update_enabled,
    set_skip_engram,
    snapshot_engram_state,
    update_engram_with_texts,
    _split_memorize_payload,
)


# ---- SRT reviser prompts (论文 Eq.1) ----
P_R_INCORRECT = "Wait, this response is not correct, let me start over."
P_R_CORRECT = "Let me rephrase the above solution."

# `_split_memorize_payload` 在显式 Q/A 输入时输出 "问题：q\n答案：a" 形式，
# 这里用同样的全/半角冒号兼容把它解析回 (q, a)。
_QA_PATTERN = re.compile(r"^问题[：:]\s*(.+?)\s*\n\s*答案[：:]\s*(.+)$", re.DOTALL)


# ============================================================
# Reward / Judge
# ============================================================
def _normalize(t: str) -> str:
    if not t:
        return ""
    return re.sub(r"\s+", " ", t).strip().lower()


def naive_match_reward(pred: str, gold: str) -> bool:
    """字符串级 reward：完全相等或互为子串视为正确。"""
    p, g = _normalize(pred), _normalize(gold)
    if not p or not g:
        return False
    if p == g:
        return True
    if len(g) <= len(p) and g in p:
        return True
    if len(p) <= len(g) and p in g:
        return True
    return False


def llm_judge_reward(model, tokenizer, device, args, question: str, pred: str, gold: str) -> bool:
    """用同模型当判分器（粗糙，仅在没有 gold 严格匹配条件时启用）。"""
    judge_messages = [
        {
            "role": "system",
            "content": (
                "你是答案判分器。仅当模型回答与参考答案在事实/数值/关键术语上一致时回答 yes，"
                "否则一律回答 no。只输出 yes 或 no，不要任何解释。"
            ),
        },
        {
            "role": "user",
            "content": (
                f"问题：{question}\n"
                f"模型回答：{pred}\n"
                f"参考答案：{gold}\n"
                "判分（yes/no）："
            ),
        },
    ]
    out = generate_answer(model, tokenizer, device, args, judge_messages).strip().lower()
    head = re.split(r"[^a-z]+", out, maxsplit=1)[0]
    return head == "yes"


# ============================================================
# Sample builders
# ============================================================
def build_revision_supervision(
    tokenizer,
    question: str,
    init_response: str,
    P_r: str,
    target_response: str,
    max_input_tokens: int,
    device,
):
    """L_revision 样本: (x, y_init, P_r) -> y_revised；只对最后一段 assistant 回复算 loss。"""
    full_messages = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": init_response},
        {"role": "user", "content": P_r},
        {"role": "assistant", "content": target_response},
    ]
    full_str = tokenizer.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False)
    full = tokenizer(
        full_str, return_tensors="pt", truncation=True, max_length=max_input_tokens
    ).to(device)

    # prefix = 全部消息但去掉最后一条 assistant，并以 generation_prompt 收尾，
    # 这样 prefix_len 之后的 token 恰好就是 y_revised。
    prefix_str = tokenizer.apply_chat_template(
        full_messages[:-1], tokenize=False, add_generation_prompt=True
    )
    prefix = tokenizer(
        prefix_str, return_tensors="pt", truncation=True, max_length=max_input_tokens
    ).to(device)

    input_ids = full.input_ids
    attention_mask = full.attention_mask

    if input_ids.shape[1] < 2:
        eos_id = tokenizer.eos_token_id or tokenizer.pad_token_id or 0
        eos = torch.tensor([[eos_id]], device=device, dtype=input_ids.dtype)
        input_ids = torch.cat([input_ids, eos], dim=1)
        attention_mask = torch.cat([attention_mask, torch.ones_like(eos)], dim=1)

    labels = input_ids.clone()
    prefix_len = min(prefix.input_ids.shape[1], labels.shape[1])
    labels[:, :prefix_len] = -100
    return input_ids, attention_mask, labels


# ============================================================
# Reviser (SRT 核心步骤)
# ============================================================
def revise_with_model(
    model, tokenizer, device, args, question: str, init_response: str, is_correct: bool
) -> Tuple[str, str]:
    """让同一模型按 SRT 提示生成修订/改写。"""
    P_r = P_R_CORRECT if is_correct else P_R_INCORRECT
    messages = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": init_response},
        {"role": "user", "content": P_r},
    ]
    return P_r, generate_answer(model, tokenizer, device, args, messages)


# ============================================================
# Question generation / QA extraction (用于 /memorize 探测)
# ============================================================
def _gen_question_from_fact(model, tokenizer, device, args, fact: str) -> str:
    """让同模型对一条事实生成一个能命中该事实的探测性问题。"""
    messages = [
        {
            "role": "system",
            "content": (
                "你是出题器。给定一条事实，生成一个能让标准答案命中该事实的简短中文问题。"
                "要求："
                "1) 只输出问题本身，不要解释、不要编号、不要引号；"
                "2) 问题要明确指向事实中的关键实体或属性；"
                "3) 不要在问题中泄露答案；"
                "4) 控制在 30 字以内。"
            ),
        },
        {"role": "user", "content": f"事实：{fact}\n请输出问题："},
    ]
    out = generate_answer(model, tokenizer, device, args, messages).strip()
    out = re.sub(r"^[\s\"'`“”‘’]*", "", out)
    out = re.sub(r"^问题[：:]\s*", "", out)
    out = out.split("\n", 1)[0].strip().strip("\"'`“”‘’")
    return out


def _extract_or_generate_qa(
    model, tokenizer, device, args, fact: str
) -> Tuple[Optional[str], Optional[str]]:
    """优先解析 '问题：q\\n答案：a' 形式，否则用模型生成 q，把整条事实当 a。"""
    m = _QA_PATTERN.match(fact.strip())
    if m:
        q, a = m.group(1).strip(), m.group(2).strip()
        if q and a:
            return q, a
    q = _gen_question_from_fact(model, tokenizer, device, args, fact)
    if not q:
        return None, None
    return q, fact


# ============================================================
# SD-Zero Phase 2: On-policy Self-Distillation
# ============================================================
def _build_distill_sample(
    tokenizer,
    question: str,
    y_init: str,
    P_r: str,
    y_revised: str,
    max_input_tokens: int,
    device,
) -> Dict:
    """构造 teacher/student 对齐输入。

    teacher 输入: (user q, assistant y_init, user P_r, assistant y_revised)  —— 强条件
    student 输入: (user q, assistant y_revised)                                —— 仅 q 条件

    监督位置：两侧最后一段 assistant 内 y_revised 的 token。通过 chat-template 重新构造
    完整序列 + prefix(add_generation_prompt=True) 来取 prefix_len，与 build_revision_supervision
    用同一套技巧，避免手动拼 token 时出现边界 token 错位。
    """
    teacher_full_msgs = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": y_init},
        {"role": "user", "content": P_r},
        {"role": "assistant", "content": y_revised},
    ]
    teacher_full_str = tokenizer.apply_chat_template(
        teacher_full_msgs, tokenize=False, add_generation_prompt=False
    )
    teacher_full = tokenizer(
        teacher_full_str,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    ).to(device)
    teacher_prefix_str = tokenizer.apply_chat_template(
        teacher_full_msgs[:-1], tokenize=False, add_generation_prompt=True
    )
    teacher_prefix = tokenizer(
        teacher_prefix_str,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    ).to(device)

    student_full_msgs = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": y_revised},
    ]
    student_full_str = tokenizer.apply_chat_template(
        student_full_msgs, tokenize=False, add_generation_prompt=False
    )
    student_full = tokenizer(
        student_full_str,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    ).to(device)
    student_prefix_str = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )
    student_prefix = tokenizer(
        student_prefix_str,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    ).to(device)

    teacher_input_ids = teacher_full.input_ids
    student_input_ids = student_full.input_ids
    teacher_prefix_len = min(teacher_prefix.input_ids.shape[1], teacher_input_ids.shape[1])
    student_prefix_len = min(student_prefix.input_ids.shape[1], student_input_ids.shape[1])

    return {
        "teacher_input_ids": teacher_input_ids,
        "teacher_attention_mask": teacher_full.attention_mask,
        "student_input_ids": student_input_ids,
        "student_attention_mask": student_full.attention_mask,
        "teacher_prefix_len": int(teacher_prefix_len),
        "student_prefix_len": int(student_prefix_len),
        "teacher_y_len": int(teacher_input_ids.shape[1] - teacher_prefix_len),
        "student_y_len": int(student_input_ids.shape[1] - student_prefix_len),
    }


def _kl_distill_loss(
    teacher_logits: torch.Tensor,  # [Y, V]
    student_logits: torch.Tensor,  # [Y, V]
    temperature: float,
) -> torch.Tensor:
    """KL(p_T || p_S) over y_revised positions, with temperature."""
    T = max(float(temperature), 1e-6)
    log_p_T = F.log_softmax(teacher_logits.float() / T, dim=-1)
    log_p_S = F.log_softmax(student_logits.float() / T, dim=-1)
    p_T = log_p_T.exp()
    return (p_T * (log_p_T - log_p_S)).sum(dim=-1).mean() * (T * T)


def _phase2_collect_distill_samples(
    model, tokenizer, device, args, pairs: List[Tuple[str, str]]
) -> List[Dict]:
    """on-policy 采样阶段：为每个 (q, a) 跑一遍 student-then-reviser。"""
    samples: List[Dict] = []
    model.eval()
    for i, (q, a) in enumerate(pairs):
        tag = f"[distill {i + 1}/{len(pairs)}]"
        with torch.no_grad():
            y_init = generate_answer(
                model, tokenizer, device, args, [{"role": "user", "content": q}]
            )
        print(f"{tag} Q: {q}")
        print(f"{tag} y_init: {y_init[:120]}{'...' if len(y_init) > 120 else ''}")

        is_correct = naive_match_reward(y_init, a)
        if (not is_correct) and args.judge == "llm":
            is_correct = llm_judge_reward(model, tokenizer, device, args, q, y_init, a)
        P_r = P_R_CORRECT if is_correct else P_R_INCORRECT
        print(f"{tag} reward = {'CORRECT' if is_correct else 'INCORRECT'}")

        with torch.no_grad():
            _, y_revised = revise_with_model(
                model, tokenizer, device, args, q, y_init, is_correct
            )
        if not y_revised or not y_revised.strip():
            print(f"{tag} 空 y_revised，跳过")
            continue

        # incorrect 路径：自我修正若未命中 a，可选择回退到 a 作为 y_revised
        if (not is_correct) and (not args.no_self_revise):
            if not naive_match_reward(y_revised, a) and args.distill_fallback_gold:
                print(f"{tag} self-revise 未命中 gold，回退到 gold 作为 y_revised")
                y_revised = a
        elif (not is_correct) and args.no_self_revise:
            y_revised = a

        print(f"{tag} y_revised: {y_revised[:120]}{'...' if len(y_revised) > 120 else ''}")

        sample = _build_distill_sample(
            tokenizer, q, y_init, P_r, y_revised, args.max_input_tokens, device
        )
        if sample["teacher_y_len"] <= 0 or sample["student_y_len"] <= 0:
            print(f"{tag} y_revised token 长度为 0，跳过")
            continue
        samples.append(sample)
    return samples


def _phase2_distill_loop(
    model,
    tokenizer,
    device,
    args,
    trainable_params,
    pairs: List[Tuple[str, str]],
):
    """SD-Zero Phase 2: On-policy Self-Distillation.

    流程 (论文 Algorithm 1 简化版，单 round, 不做 teacher 同步):
      Sampling phase (on-policy at collection time):
        对每条 (q, a):
          y_init    ~ π_θ(·|q)                          (student-as-generator)
          r         = reward(y_init, a)                  (naive / llm judge)
          P_r       = "rephrase" if r else "start over"
          y_revised ~ π_θ(·|q, y_init, P_r)              (same model as reviser)
            • 若 incorrect 路径自我修正未命中 a 且 --distill_fallback_gold，则用 a 替换
      Training phase (max_steps round-robin):
          teacher_logits = model(q, y_init, P_r, y_revised)   [no_grad]
          student_logits = model(q, y_revised)                [with grad]
          loss = KL(p_T || p_S) on y_revised tokens
          backward → 仅 engram 参数更新

    teacher 用 live model (共享参数) + no_grad，每步随 student 漂移。论文里 round 内
    是固定 teacher 的，但单 round 步数较少时 (我们一般 100~500) 可以接受这个近似。
    """
    if not pairs:
        return

    prev_skip = args.skip_engram
    set_skip_engram(False)
    prev_mem_write = False
    try:
        set_memory_update_enabled(True)
        prev_mem_write = True
    except Exception:
        prev_mem_write = False

    try:
        # ---- 1) Build distill samples (on-policy at collection time) ----
        distill_samples = _phase2_collect_distill_samples(
            model, tokenizer, device, args, pairs
        )
        if not distill_samples:
            print("[Phase 2] 没有可用的 distill 样本，跳过。")
            return

        # ---- 2) Training loop ----
        model.train()
        dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
        autocast_ctx = (
            nullcontext() if "cuda" not in device else torch.cuda.amp.autocast(dtype=dtype)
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

        max_steps = max(int(args.distill_steps if args.distill_steps > 0 else args.steps), 1)
        T = float(args.distill_temperature)
        loss_ema: Optional[float] = None
        teacher_snapshot = snapshot_engram_state(model) if args.fixed_teacher_snapshot else None

        print(
            f"[Phase 2] 开始 self-distillation: max_steps={max_steps}, T={T}, "
            f"samples={len(distill_samples)}, "
            f"teacher={'fixed_snapshot' if teacher_snapshot is not None else 'live'}"
        )

        for step in range(max_steps):
            sample = distill_samples[step % len(distill_samples)]
            lr = get_lr(step + 1, max_steps, args.learning_rate)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)

            if teacher_snapshot is None:
                with torch.no_grad():
                    with autocast_ctx:
                        teacher_logits = model(
                            input_ids=sample["teacher_input_ids"],
                            attention_mask=sample["teacher_attention_mask"],
                            use_cache=False,
                        ).logits.detach()
            else:
                student_snapshot = snapshot_engram_state(model)
                try:
                    restore_engram_state(model, teacher_snapshot)
                    with torch.no_grad():
                        with autocast_ctx:
                            teacher_logits = model(
                                input_ids=sample["teacher_input_ids"],
                                attention_mask=sample["teacher_attention_mask"],
                                use_cache=False,
                            ).logits.detach()
                finally:
                    restore_engram_state(model, student_snapshot)

            with autocast_ctx:
                student_out = model(
                    input_ids=sample["student_input_ids"],
                    attention_mask=sample["student_attention_mask"],
                    use_cache=False,
                )

            # 取 y_revised 区段对应的 logit：logits[i] 预测 input_ids[i+1]，
            # y_revised 第一个 token 索引 = prefix_len，对应预测 logit 索引 = prefix_len-1
            t_start = max(sample["teacher_prefix_len"] - 1, 0)
            s_start = max(sample["student_prefix_len"] - 1, 0)
            n = min(
                sample["teacher_y_len"],
                sample["student_y_len"],
                teacher_logits.shape[1] - t_start,
                student_out.logits.shape[1] - s_start,
            )
            if n <= 0:
                continue

            teacher_y_logits = teacher_logits[0, t_start : t_start + n, :]
            student_y_logits = student_out.logits[0, s_start : s_start + n, :]
            kl = _kl_distill_loss(teacher_y_logits, student_y_logits, T)

            scaler.scale(kl).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            cur = float(kl.item())
            loss_ema = (
                cur
                if loss_ema is None
                else args.loss_ema_beta * loss_ema + (1 - args.loss_ema_beta) * cur
            )

            if (step + 1) % args.log_interval == 0 or step == max_steps - 1:
                print(
                    "[Phase 2] step={}/{} kl={:.6f} kl_ema={:.6f} lr={:.3e} y_len={}".format(
                        step + 1, max_steps, cur, float(loss_ema), float(lr), n
                    )
                )

        model.eval()
    finally:
        if prev_mem_write:
            try:
                set_memory_update_enabled(False)
            except Exception:
                pass
        set_skip_engram(prev_skip)


def collect_srt_samples(
    model,
    tokenizer,
    device,
    args,
    question: str,
    gold: Optional[str],
    last_response: Optional[str] = None,
    is_correct: Optional[bool] = None,
):
    """
    跑一次 self-revision 痕迹，产出 1~2 条训练样本 (revision + generation)。
    返回: (samples, raw_texts, target, P_r, is_correct)
    """
    # --- Step 1: y_init ---
    if last_response is None:
        init_messages = [{"role": "user", "content": question}]
        last_response = generate_answer(model, tokenizer, device, args, init_messages)
    print(f"[SRT] y_init: {last_response[:200]}{'...' if len(last_response) > 200 else ''}")

    # --- Step 2: reward ---
    if is_correct is None:
        if gold is not None:
            is_correct = (
                llm_judge_reward(model, tokenizer, device, args, question, last_response, gold)
                if args.judge == "llm"
                else naive_match_reward(last_response, gold)
            )
        else:
            is_correct = False  # 无 gold 时默认按"需要纠错"处理
    print(f"[SRT] reward = {'CORRECT' if is_correct else 'INCORRECT'}")

    # --- Step 3: target via reviser (or gold fallback) ---
    target: Optional[str] = None
    P_r = P_R_CORRECT if is_correct else P_R_INCORRECT

    if is_correct:
        # rephrase 路径：模型自己改写
        if not args.no_self_revise:
            _, target = revise_with_model(model, tokenizer, device, args, question, last_response, True)
        if not target or not target.strip():
            target = gold if gold else last_response
    else:
        # correction 路径：先尝试自我修正，过判定后采用；否则回退到 gold
        if (not args.no_self_revise) and gold is not None:
            for attempt in range(args.max_revise_attempts):
                _, candidate = revise_with_model(
                    model, tokenizer, device, args, question, last_response, False
                )
                if not candidate.strip():
                    continue
                ok = naive_match_reward(candidate, gold) or (
                    args.judge == "llm"
                    and llm_judge_reward(model, tokenizer, device, args, question, candidate, gold)
                )
                if ok:
                    target = candidate
                    print(f"[SRT] self-revision succeeded at attempt {attempt + 1}.")
                    break
        if target is None:
            target = gold if gold else last_response
            print("[SRT] using gold/fallback as target.")

    # --- Step 4: build training samples ---
    samples: List = []
    raw_texts: List[str] = []

    rev_sample = build_revision_supervision(
        tokenizer, question, last_response, P_r, target, args.max_input_tokens, device
    )
    samples.append(rev_sample)
    raw_texts.append(f"{question}\n{target}")

    if not args.skip_generation_loss:
        gen_sample = build_qa_inputs(tokenizer, question, target, args.max_input_tokens, device)
        samples.append(gen_sample)
        raw_texts.append(f"{question}\n{target}")

    return samples, raw_texts, target, P_r, is_correct


# ============================================================
# Argparse helpers
# ============================================================
def parse_correct_arg(rest: str) -> Tuple[Optional[str], str]:
    """支持两种形式：'<gold>' 基于上一轮 / '<q> ||| <gold>' 一次性给对。"""
    if "|||" in rest:
        q, g = rest.split("|||", 1)
        return q.strip() or None, g.strip()
    return None, rest.strip()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="EngramQwen + SRT(Self-Revision Training) 在线反馈学习脚本"
    )

    # -------- 模型/加载 (与 infer_engram_qwen 一致) --------
    parser.add_argument("--model_name_or_path", type=str, default="/app/weights/Qwen3-4B")
    parser.add_argument("--tokenizer_path", type=str, default="/app/weights/Qwen3-4B")
    parser.add_argument("--engram_weight_path", type=str, default="/app/memoryLLM/checkpoints/qwen4b_engram")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "bfloat16"])
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default="flash_attention_2",
        choices=["eager", "sdpa", "flash_attention_2"],
    )
    parser.add_argument("--engram_vocab_size", type=str, default="20000,2000")
    parser.add_argument("--engram_layer_ids", type=str, default="0,1,3,5,7,9,11,13")
    parser.add_argument("--n_head_per_ngram", type=int, default=2)
    parser.add_argument("--skip_engram", action="store_true")

    # -------- 生成参数 --------
    parser.add_argument("--system_prompt", type=str, default="")
    parser.add_argument("--history_turns", type=int, default=4)
    parser.add_argument("--max_input_tokens", type=int, default=2048)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)

    # -------- /memorize 兼容（直接调用 infer_engram_qwen 内部逻辑） --------
    parser.add_argument("--memorize_text", type=str, default="")
    parser.add_argument("--memorize_file", type=str, default="")

    # -------- 训练循环 (复用 update_engram_with_texts 全部参数) --------
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--auto_stop", action="store_true")
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--auto_stop_default_max_steps", type=int, default=2000)
    parser.add_argument("--min_steps", type=int, default=50)
    parser.add_argument("--stop_loss", type=float, default=0.0)
    parser.add_argument("--stop_surprise_ratio", type=float, default=0.8)
    parser.add_argument("--stop_patience", type=int, default=20)
    parser.add_argument("--loss_ema_beta", type=float, default=0.98)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--auto_save_on_memorize", action="store_true")
    parser.add_argument("--save_name", type=str, default="engram_srt.pth")

    # Surprise / context-switch / replay
    parser.add_argument("--enable_surprise_lr", action="store_true")
    parser.add_argument("--surprise_ema_beta", type=float, default=0.98)
    parser.add_argument("--surprise_lr_power", type=float, default=1.0)
    parser.add_argument("--surprise_lr_mult_min", type=float, default=0.5)
    parser.add_argument("--surprise_lr_mult_max", type=float, default=2.0)
    parser.add_argument("--enable_context_switch", action="store_true")
    parser.add_argument("--ctx_switch_sim_threshold", type=float, default=0.08)
    parser.add_argument("--ctx_reset_momentum", action="store_false")
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--ctx_weight_decay", type=float, default=0.01)
    parser.add_argument("--ctx_weight_decay_steps", type=int, default=20)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--enable_replay", action="store_true")
    parser.add_argument("--replay_buffer_size", type=int, default=128)
    parser.add_argument("--replay_min_size", type=int, default=16)
    parser.add_argument("--replay_surprise_ratio", type=float, default=1.6)
    parser.add_argument("--replay_surprise_abs", type=float, default=0.0)
    parser.add_argument("--replay_k", type=int, default=2)
    parser.add_argument("--replay_lr_mult", type=float, default=0.5)

    # -------- SRT 专用 --------
    parser.add_argument(
        "--judge",
        type=str,
        default="naive",
        choices=["naive", "llm"],
        help="reward 判定方式：naive=字符串匹配；llm=用同模型自评",
    )
    parser.add_argument(
        "--max_revise_attempts",
        type=int,
        default=2,
        help="自我修正最多尝试次数（incorrect 路径）",
    )
    parser.add_argument(
        "--no_self_revise",
        action="store_true",
        help="不做自我修正，直接用 gold 作为 target（更快、监督更强）",
    )
    parser.add_argument(
        "--skip_generation_loss",
        action="store_true",
        help="只训练 L_revision，不训练 L_generation",
    )
    parser.add_argument(
        "--rephrase_on_correct",
        action="store_true",
        help="/verify 正确时也做 rephrase 风格 SRT，否则跳过更新",
    )

    # -------- /memorize 行为开关 --------
    parser.add_argument(
        "--memorize_distill",
        action="store_true",
        help="/memorize 触发 SD-Zero Phase 2 (on-policy self-distillation) 路径；"
             "未设置时退回纯 continue-pretrain (拆点+裸事实记忆)",
    )
    parser.add_argument(
        "--memorize_skip_continue_pretrain",
        action="store_true",
        help="--memorize_distill 启用时，是否跳过裸事实 continue-pretrain（默认会一起跑）",
    )
    parser.add_argument(
        "--distill_steps",
        type=int,
        default=0,
        help="Phase 2 训练步数；0 表示沿用 --steps",
    )
    parser.add_argument(
        "--distill_temperature",
        type=float,
        default=1.0,
        help="distill 温度 T (KL(p_T/T || p_S/T)); >1 软化分布",
    )
    parser.add_argument(
        "--fixed_teacher_snapshot",
        action="store_true",
        help="Phase 2 训练前固定一份 Engram teacher snapshot，避免 live teacher 随 student 漂移",
    )
    parser.add_argument(
        "--distill_fallback_gold",
        action="store_true",
        help="incorrect 路径自我修正未命中 gold 时，用 gold 替换 y_revised",
    )

    parser.add_argument(
        "--prompt",
        type=str,
        default="",
        help="若设置则非交互：直接生成回答后退出",
    )
    return parser


# ============================================================
# Main interactive loop
# ============================================================
def _print_banner():
    print("=" * 64)
    print("SRT 交互模式可用命令：")
    print("  /memorize <text>            : 拆点 + continue-pretrain"
          " [+ --memorize_distill 时再做 SD-Zero Phase 2 自蒸馏]")
    print("  /correct <gold>             : 用 gold 修正上一回合答案 (incorrect → SRT)")
    print("  /correct <q> ||| <gold>     : 一次性给 (问题, 参考答案) 对")
    print("  /verify                     : 标记上一回合为正确 (需 --rephrase_on_correct)")
    print("  exit / quit / q             : 退出")
    print("=" * 64)


def _save_if_needed(args, model):
    if args.auto_save_on_memorize:
        save_path = args.engram_weight_path or args.save_name
        save_engram_weights(model, save_path)
        print(f"已保存 engram 权重到: {save_path}")


def _run_memorize_cmd(model, tokenizer, device, args, trainable_params, payload: str):
    """
    /memorize 流程：

      1) 用 LLM 把输入文本拆成原子知识点；
      2) (默认) 对每条知识点做 continue-pretrain，作为裸事实写入；
      3) 若 --memorize_distill 开启:
           a. 解析或生成探测 (q, a) 对；
           b. 跑 SD-Zero Phase 2 on-policy self-distillation：
                y_init  ~ π_θ(·|q)
                P_r     基于 reward(y_init, a) 选择
                y_revised ~ π_θ(·|q, y_init, P_r)         (teacher 强条件)
                训练: KL(p_T(y_revised | q, y_init, P_r) ||
                         p_S(y_revised | q))             (student 仅 q 条件)
           Phase 2 只反传 engram 参数。
      可用 --memorize_skip_continue_pretrain 跳过 step 2。
    """
    points = _split_memorize_payload(model, tokenizer, device, args, payload)
    if not points:
        print("未提取到可训练的知识点，跳过。\n")
        return

    # ---- (2) 裸事实 continue-pretrain ----
    if not args.memorize_skip_continue_pretrain:
        samples = [
            build_continue_pretrain_inputs(tokenizer, p, args.max_input_tokens, device)
            for p in points
        ]
        print(f"[Phase 1-cp] continue-pretrain on {len(samples)} 条原子事实")
        update_engram_with_texts(
            model, samples, device, args, trainable_params, raw_texts=points
        )

    # ---- (3) Phase 2 self-distillation ----
    if args.memorize_distill:
        pairs: List[Tuple[str, str]] = []
        for i, fact in enumerate(points):
            q, a = _extract_or_generate_qa(model, tokenizer, device, args, fact)
            tag = f"[memorize {i + 1}/{len(points)}]"
            if not q or not a:
                print(f"{tag} 无法构造 (q, a)，跳过该点")
                continue
            print(f"{tag} fact: {fact[:120]}{'...' if len(fact) > 120 else ''}")
            print(f"{tag} (q, a) → q: {q}")
            pairs.append((q, a))

        if pairs:
            _phase2_distill_loop(
                model, tokenizer, device, args, trainable_params, pairs
            )
        else:
            print("[Phase 2] 没有可用的 (q, a) 对，跳过 self-distillation。")

    _save_if_needed(args, model)
    print("增量记忆完成。\n")


def _run_correct_cmd(
    model,
    tokenizer,
    device,
    args,
    trainable_params,
    last_question: Optional[str],
    last_response: Optional[str],
    rest: str,
):
    inline_q, gold = parse_correct_arg(rest)
    target_q = inline_q or last_question
    if not target_q or not gold:
        print("用法: /correct <gold>(基于上一轮)  或  /correct <问题> ||| <参考答案>\n")
        return last_question, last_response

    # 若用户给了新问题，则需要重新生成 y_init；否则复用上一轮答案
    init_resp = None if inline_q is not None else last_response

    samples, raw_texts, target, _P_r, _is_correct = collect_srt_samples(
        model,
        tokenizer,
        device,
        args,
        question=target_q,
        gold=gold,
        last_response=init_resp,
        is_correct=False,  # /correct 显式表示原答案错
    )
    print(f"[SRT] target: {target[:200]}{'...' if len(target) > 200 else ''}")
    update_engram_with_texts(
        model, samples, device, args, trainable_params, raw_texts=raw_texts
    )
    _save_if_needed(args, model)
    print("SRT 修正完成。\n")
    return target_q, target


def _run_verify_cmd(
    model,
    tokenizer,
    device,
    args,
    trainable_params,
    last_question: Optional[str],
    last_response: Optional[str],
):
    if not last_question or not last_response:
        print("没有可校验的上一回合答案。\n")
        return
    if not args.rephrase_on_correct:
        print("已记录正确（默认不更新）。如需 rephrase 训练请加 --rephrase_on_correct。\n")
        return
    samples, raw_texts, target, _P_r, _is_correct = collect_srt_samples(
        model,
        tokenizer,
        device,
        args,
        question=last_question,
        gold=None,
        last_response=last_response,
        is_correct=True,
    )
    print(f"[SRT] rephrased target: {target[:200]}{'...' if len(target) > 200 else ''}")
    update_engram_with_texts(
        model, samples, device, args, trainable_params, raw_texts=raw_texts
    )
    _save_if_needed(args, model)
    print("SRT(rephrase) 完成。\n")


def main():
    args = build_arg_parser().parse_args()
    device = args.device

    model, tokenizer = load_model_and_tokenizer(args, device)
    args._tokenizer_for_ctx = tokenizer  # for context-switch detection
    trainable_params = prepare_trainable_engram_params(model)

    if args.prompt:
        messages = build_messages(args.system_prompt, [], args.prompt)
        print(generate_answer(model, tokenizer, device, args, messages))
        return

    _print_banner()
    history: List[dict] = []
    last_question: Optional[str] = None
    last_response: Optional[str] = None

    while True:
        try:
            query = input("用户: ").strip()
        except EOFError:
            break
        if not query:
            continue
        if query.lower() in {"exit", "quit", "q"}:
            break

        if query.startswith("/memorize"):
            text = query[len("/memorize") :].strip()
            if not text:
                print("请在 /memorize 后输入需要记忆的文本。\n")
                continue
            _run_memorize_cmd(model, tokenizer, device, args, trainable_params, text)
            continue

        if query.startswith("/correct"):
            rest = query[len("/correct") :].strip()
            last_question, last_response = _run_correct_cmd(
                model,
                tokenizer,
                device,
                args,
                trainable_params,
                last_question,
                last_response,
                rest,
            )
            continue

        if query.startswith("/verify"):
            _run_verify_cmd(
                model,
                tokenizer,
                device,
                args,
                trainable_params,
                last_question,
                last_response,
            )
            continue

        # 普通问答
        messages = build_messages(args.system_prompt, history, query)
        answer = generate_answer(model, tokenizer, device, args, messages)
        print(f"助手: {answer}\n")
        last_question = query
        last_response = answer
        history.append({"role": "user", "content": query})
        history.append({"role": "assistant", "content": answer})
        if args.history_turns >= 0:
            keep_pairs = args.history_turns * 2
            if len(history) > keep_pairs:
                history = history[-keep_pairs:]


if __name__ == "__main__":
    main()
