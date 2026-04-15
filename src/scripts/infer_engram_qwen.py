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
from model.engram_qwen import EngramQwenForCausalLM, set_skip_engram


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


def get_engram_state_dict(model):
    state_dict = model.state_dict()
    return {
        k: (v.half().cpu() if torch.is_floating_point(v) else v.cpu())
        for k, v in state_dict.items()
        if "engram" in k
    }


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
        if not os.path.exists(args.engram_weight_path):
            raise FileNotFoundError(f"engram 权重文件不存在: {args.engram_weight_path}")

        weight_path = args.engram_weight_path
        # Support both PyTorch .pth and .safetensors checkpoints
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
        print(f"已加载 engram 权重: {weight_path}")
        print(f"missing_keys={len(missing)}, unexpected_keys={len(unexpected)}")
        print(f"all missing_keys=: {missing}")

    set_skip_engram(args.skip_engram)
    model.eval()
    return model, tokenizer


def _split_memorize_payload(model, tokenizer, device, args, payload: str, *, max_points: int = 30):
    """Split a /memorize payload into multiple knowledge points.

    Goals:
    - If the user already provided an explicit QA (Q:/A: or '||'), keep it as-is.
    - If the payload is a blob of knowledge, split it into digestible points that can
      each be turned into a (question, answer) training sample.

    Returns: list[tuple[str, str]]
    """
    import re

    s = (payload or "").strip()
    if not s:
        return []

    # Keep explicit QA formats intact (do not split)
    m = re.search(r"\bQ\s*:\s*(.+?)\s+\bA\s*:\s*(.+)$", s, flags=re.IGNORECASE | re.DOTALL)
    if m:
        q = m.group(1).strip()
        a = m.group(2).strip()
        return [(q, a)] if (q and a) else []
    if "||" in s:
        q, a = s.split("||", 1)
        q = q.strip()
        a = a.strip()
        return [(q, a)] if (q and a) else []

    split_messages = [
        {
            "role": "system",
            "content": (
                "你是知识点拆分助手。"
                "请把用户输入文本提炼为若干条可用于训练的问答对。"
                "每条包含 question 和 answer 两个字段。"
                "question 要简洁、明确，可直接提问。"
                "answer 要准确、完整，且只包含对应问题的答案。"
                "避免重复和过细碎片化。"
                f"最多输出 {max_points} 条。"
                "只输出 JSON 数组，不要输出任何额外解释。"
                "输出格式示例: "
                '[{"question":"...","answer":"..."},{"question":"...","answer":"..."}]'
            ),
        },
        {
            "role": "user",
            "content": (
                "请提炼以下文本并仅返回 JSON 数组（每个元素含 question/answer）:\n\n"
                f"{s}"
            ),
        },
    ]

    qa_pairs = []
    try:
        llm_output = generate_answer(model, tokenizer, device, args, split_messages).strip()
        parsed = None
        try:
            parsed = json.loads(llm_output)
        except json.JSONDecodeError:
            match = re.search(r"\[[\s\S]*\]", llm_output)
            if match:
                parsed = json.loads(match.group(0))

        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict):
                    q = str(item.get("question", "")).strip()
                    a = str(item.get("answer", "")).strip()
                    if q and a:
                        qa_pairs.append((q, a))
                    continue
                if isinstance(item, str):
                    text = item.strip()
                    if text:
                        qa_pairs.append(("这段内容的要点是什么？", text))
    except Exception as e:
        print(f"[warn] LLM 提炼 QA 失败，回退规则切分: {e}")

    # Fallback: if LLM output is empty/invalid, use simple rule-based split.
    if not qa_pairs:
        candidates = re.split(r"[\n；;。!?！？]+", s)
        for c in candidates:
            text = c.strip(" \t\r\n-•")
            if text:
                qa_pairs.append(("这段内容的要点是什么？", text))

    # Deduplicate while preserving order and cap by max_points.
    seen = set()
    uniq_pairs = []
    for q, a in qa_pairs:
        key = (q, a)
        if key not in seen:
            seen.add(key)
            uniq_pairs.append((q, a))
        if len(uniq_pairs) >= max_points:
            break
    
    print(uniq_pairs)
    return uniq_pairs if uniq_pairs else [("这段内容的要点是什么？", s)]


def get_lr(current_step, total_steps, lr):
    return lr*(0.1 + 0.45*(1 + math.cos(math.pi * current_step / total_steps)))

def update_engram_with_texts(model, tokenizer, device, args, trainable_params, texts):
    """Update Engram with a list of text payloads.

    Each payload is parsed into (question, answer) and trained in chat format.
    """
    if len(texts) == 0:
        return
    prev_skip_flag = args.skip_engram
    set_skip_engram(False)

    qa_pairs = []
    for t in texts:
        # 1) Split payload into multiple knowledge points
        qa_pairs.extend(_split_memorize_payload(model, tokenizer, device, args, t))

    if not qa_pairs:
        return model

    samples = [
        build_qa_inputs(tokenizer, q, a, args.max_input_tokens, device)
        for (q, a) in qa_pairs
    ]
    model.train()
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = nullcontext() if "cuda" not in device else torch.cuda.amp.autocast(dtype=dtype)
    scaler = torch.cuda.amp.GradScaler(enabled=("cuda" in device and args.dtype == "float16"))
    optimizer = torch.optim.AdamW(trainable_params, lr=args.learning_rate)
    total_steps = max(args.steps, 1)
    for step in range(total_steps):
        lr = get_lr(step + 1, total_steps, args.learning_rate)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        sample = samples[step % len(samples)]
        input_ids, attention_mask, labels = sample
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
        torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        if (step + 1) % args.log_interval == 0 or step == total_steps - 1:
            print(f"step={step + 1}/{total_steps}, loss={loss.item():.6f}, lr={lr:.8f}")
    model.eval()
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
        "repetition_penalty": args.repetition_penalty,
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
        generation_kwargs.update({"do_sample": False})

    with torch.no_grad():
        output_ids = model.generate(**generation_kwargs)

    new_tokens = output_ids[0][inputs.input_ids.shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description="EngramQwen 交互脚本（推理 + /memorize 增量知识更新）")
    parser.add_argument("--model_name_or_path", type=str, default="/app/weights/Qwen3-0.6B")
    parser.add_argument("--tokenizer_path", type=str, default="/app/weights/Qwen3-0.6B")
    parser.add_argument("--engram_weight_path", type=str, default="/app/memoryLLM/checkpoints/Apr06_16-05-09/checkpoint-118645/model.safetensors")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "bfloat16"])
    parser.add_argument("--attn_implementation", type=str, default="flash_attention_2", choices=["eager", "sdpa", "flash_attention_2"])
    parser.add_argument("--engram_vocab_size", type=str, default="20000,2000")
    parser.add_argument("--engram_layer_ids", type=str, default="1,3,5,7,9")
    parser.add_argument("--n_head_per_ngram", type=int, default=2)
    parser.add_argument("--skip_engram", action="store_true", help="若设置则跳过 engram 注入")
    parser.add_argument("--system_prompt", type=str, default="")
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--history_turns", type=int, default=4)
    parser.add_argument("--max_input_tokens", type=int, default=2048)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--repetition_penalty", type=float, default=1.05)
    parser.add_argument("--memorize_text", type=str, default="")
    parser.add_argument("--memorize_file", type=str, default="")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--auto_save_on_memorize", action="store_true")
    parser.add_argument("--save_name", type=str, default="engram_updated.pth")
    args = parser.parse_args()

    device = args.device
    model, tokenizer = load_model_and_tokenizer(args, device)
    trainable_params = prepare_trainable_engram_params(model)

    startup_texts = load_memorize_texts(args)
    if len(startup_texts) > 0:
        print(f"启动时加载待记忆样本数: {len(startup_texts)}")
        model = update_engram_with_texts(model, tokenizer, device, args, trainable_params, startup_texts)
        if args.auto_save_on_memorize:
            save_path = args.engram_weight_path if args.engram_weight_path else args.save_name
            save_engram_weights(model, save_path)
            print(f"已保存 engram 权重到: {save_path}")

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
            model = update_engram_with_texts(model, tokenizer, device, args, trainable_params, [text])
            if args.auto_save_on_memorize:
                save_path = args.engram_weight_path if args.engram_weight_path else args.save_name
                save_engram_weights(model, save_path)
                print(f"已保存 engram 权重到: {save_path}")
            print("增量记忆完成。\n")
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
