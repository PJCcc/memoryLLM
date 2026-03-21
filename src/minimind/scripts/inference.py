# coding=utf-8
import os
import sys
import argparse
import torch
from transformers import AutoTokenizer

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model.model_minimind_engram import MiniMindConfig, MiniMindForCausalLM


def load_model_and_tokenizer(args, device):
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    config = MiniMindConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        max_position_embeddings=args.max_position_embeddings,
        use_moe=bool(args.use_moe),
        inference_rope_scaling=args.inference_rope_scaling
    )
    model = MiniMindForCausalLM(config)
    state_dict = torch.load(args.checkpoint_path, map_location=device)
    model.load_state_dict(state_dict, strict=True)
    model = model.eval().to(device)
    print(f"MiniMind模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
    return model, tokenizer


def build_messages(system_prompt, history, user_text):
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_text})
    return messages


def generate_answer(model, tokenizer, device, args, messages):
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors='pt', truncation=True, max_length=args.max_input_tokens).to(device)
    generation_kwargs = {
        "input_ids": inputs.input_ids,
        "attention_mask": inputs.attention_mask,
        "max_new_tokens": args.max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "repetition_penalty": args.repetition_penalty,
    }
    if args.temperature > 0:
        generation_kwargs.update({
            "do_sample": True,
            "temperature": args.temperature,
            "top_p": args.top_p
        })
    else:
        generation_kwargs.update({"do_sample": False})

    with torch.no_grad():
        output_ids = model.generate(**generation_kwargs)

    new_tokens = output_ids[0][inputs.input_ids.shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def main():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    parser = argparse.ArgumentParser(description='MiniMind inference script')
    parser.add_argument('--tokenizer_path', default=os.path.join(base_dir, 'model'), type=str)
    parser.add_argument('--checkpoint_path', default=os.path.join(base_dir, 'checkpoints', 'full_sft_512.pth'), type=str)
    parser.add_argument('--hidden_size', default=512, type=int)
    parser.add_argument('--num_hidden_layers', default=8, type=int)
    parser.add_argument('--max_position_embeddings', default=32768, type=int)
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1])
    parser.add_argument('--inference_rope_scaling', action='store_true', default=False)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str)
    parser.add_argument('--max_input_tokens', default=2048, type=int)
    parser.add_argument('--max_new_tokens', default=512, type=int)
    parser.add_argument('--temperature', default=0.7, type=float)
    parser.add_argument('--top_p', default=0.9, type=float)
    parser.add_argument('--repetition_penalty', default=1.05, type=float)
    parser.add_argument('--history_turns', default=4, type=int)
    parser.add_argument('--system_prompt', default='', type=str)
    parser.add_argument('--prompt', default='', type=str)
    args = parser.parse_args()

    device = args.device
    model, tokenizer = load_model_and_tokenizer(args, device)
    print(model)

    if args.prompt:
        messages = build_messages(args.system_prompt, [], args.prompt)
        answer = generate_answer(model, tokenizer, device, args, messages)
        print(answer)
        return

    history = []
    while True:
        query = input('用户: ').strip()
        if query.lower() in {'exit', 'quit', 'q'}:
            break
        messages = build_messages(args.system_prompt, history, query)
        answer = generate_answer(model, tokenizer, device, args, messages)
        print(f'助手: {answer}\n')
        history.append({"role": "user", "content": query})
        history.append({"role": "assistant", "content": answer})
        keep = max(args.history_turns, 0) * 2
        if keep > 0:
            history = history[-keep:]
        else:
            history = []


if __name__ == '__main__':
    main()

