import copy
import os
import random
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import transformers
from datasets import load_dataset
from PIL import Image
from torch.utils.data import Dataset
from transformers import AutoTokenizer, Trainer, TrainerCallback

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from model.engram import EngramConfig, set_global_step
from model.engram_qwen_vl import (  # noqa: E402
    EngramQwenVLForCausalLM,
    VisualEngramConfig,
    set_memory_update_enabled,
    set_skip_engram,
    set_skip_visual_engram,
)


local_rank = None


def rank0_print(*args):
    if local_rank in (-1, 0, None):
        print(*args)


def parse_int_list(value: Sequence[int] | str) -> List[int]:
    if isinstance(value, list):
        return [int(x) for x in value]
    return [int(x.strip()) for x in str(value).split(",") if x.strip()]


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def infer_dataset_builder(path_or_name: str) -> Tuple[str, Dict[str, str]]:
    if any(token in path_or_name for token in ["*.parquet", ".parquet"]):
        return "parquet", {"data_files": path_or_name}
    if path_or_name.endswith(".json") or path_or_name.endswith(".jsonl"):
        return "json", {"data_files": path_or_name}
    return path_or_name, {}


def load_hf_dataset(path_or_name: str):
    builder, kwargs = infer_dataset_builder(path_or_name)
    return load_dataset(builder, split="train", **kwargs)


def split_indices(size: int, eval_ratio: float, seed: int) -> Tuple[List[int], List[int]]:
    idx = list(range(size))
    rng = random.Random(seed)
    rng.shuffle(idx)
    eval_size = max(1, int(size * eval_ratio)) if size > 1 else 0
    eval_idx = idx[:eval_size]
    train_idx = idx[eval_size:]
    if not train_idx and eval_idx:
        train_idx = eval_idx[:1]
        eval_idx = eval_idx[1:]
    return train_idx, eval_idx


def build_text_sample(tokenizer, text: str, max_length: int) -> Dict[str, List[int]]:
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
    )
    input_ids = encoded["input_ids"]
    labels = input_ids.copy()
    return {"input_ids": input_ids, "labels": labels}


def build_vl_chat_sample(
    tokenizer,
    prompt: str,
    answer: str,
    max_length: int,
) -> Dict[str, List[int]]:
    if hasattr(tokenizer, "apply_chat_template"):
        full_messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ]
        full_str = tokenizer.apply_chat_template(
            full_messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        full = tokenizer(full_str, truncation=True, max_length=max_length)

        prefix_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        prefix = tokenizer(prefix_str, truncation=True, max_length=max_length)

        input_ids = full["input_ids"]
        labels = input_ids.copy()
        prefix_len = min(len(prefix["input_ids"]), len(labels))
        for i in range(prefix_len):
            labels[i] = -100
        return {"input_ids": input_ids, "labels": labels}

    fallback = f"User: {prompt}\nAssistant: {answer}"
    return build_text_sample(tokenizer, fallback, max_length=max_length)


def load_image_tensor(image_path: str, image_size: int) -> torch.Tensor:
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        img = img.resize((image_size, image_size), Image.BICUBIC)
        arr = np.asarray(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    tensor = (tensor - 0.5) / 0.5
    return tensor


@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="Qwen/Qwen3-0.6B")
    tokenizer_name_or_path: Optional[str] = field(default=None)
    engram_vocab_size: str = field(default="20000,2000")
    engram_layer_ids: str = field(default="1,3,5,7,9")
    n_head_per_ngram: int = field(default=2)
    visual_layer_ids: str = field(default="3,7,11")
    visual_feature_dim: int = field(default=1024)
    memory_key_dim: int = field(default=256)
    memory_capacity: int = field(default=8192)
    retrieval_topk: int = field(default=32)
    retrieval_temperature: float = field(default=1.0)
    torch_dtype: str = field(default="bfloat16")


@dataclass
class DataArguments:
    text_data_path: str = field(default="")
    vl_data_path: str = field(default="")
    text_field: str = field(default="text")
    image_field: str = field(default="image_path")
    prompt_field: str = field(default="prompt")
    answer_field: str = field(default="answer")
    eval_ratio: float = field(default=0.02)
    image_size: int = field(default=336)


@dataclass
class StageArguments:
    stage1_steps: int = field(default=1000)
    stage2_steps: int = field(default=1000)
    stage3_steps: int = field(default=1000)
    stage3_text_replay_ratio: float = field(default=0.3)
    stage1_lr: float = field(default=1e-3)
    stage2_lr: float = field(default=5e-4)
    stage3_lr_engram: float = field(default=1e-4)
    stage3_lr_visual: float = field(default=3e-4)
    stage4_eval_samples: int = field(default=64)
    stage4_enable: bool = field(default=True)


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    model_max_length: int = field(default=2048)
    remove_unused_columns: bool = field(default=False)
    dataloader_num_workers: int = field(default=2)


class TextMemoryDataset(Dataset):
    def __init__(self, texts: List[str], tokenizer, max_length: int):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        sample = build_text_sample(self.tokenizer, self.texts[idx], self.max_length)
        sample["pixel_values"] = None
        return sample


class VLMemoryDataset(Dataset):
    def __init__(
        self,
        records: List[Dict[str, str]],
        tokenizer,
        max_length: int,
        image_size: int,
    ):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.image_size = image_size

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        item = self.records[idx]
        sample = build_vl_chat_sample(
            self.tokenizer,
            prompt=item["prompt"],
            answer=item["answer"],
            max_length=self.max_length,
        )
        sample["pixel_values"] = load_image_tensor(item["image_path"], self.image_size)
        return sample


class MemoryDataCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features: List[Dict]):
        max_len = max(len(x["input_ids"]) for x in features)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0

        input_ids, attention_mask, labels = [], [], []
        has_image = all(x.get("pixel_values") is not None for x in features)
        pixel_values = []

        for feat in features:
            ids = feat["input_ids"]
            lbs = feat["labels"]
            pad_len = max_len - len(ids)
            input_ids.append(ids + [pad_id] * pad_len)
            attention_mask.append([1] * len(ids) + [0] * pad_len)
            labels.append(lbs + [-100] * pad_len)
            if has_image:
                pixel_values.append(feat["pixel_values"])

        batch = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
        if has_image:
            batch["pixel_values"] = torch.stack(pixel_values, dim=0)
        return batch


class GlobalStepCallback(TrainerCallback):
    def on_step_begin(self, args, state, control, **kwargs):
        set_global_step(state.global_step)


class ClearVisualMemoryCallback(TrainerCallback):
    def _clear(self, model):
        core = unwrap_model(model)
        qwen = getattr(core, "model", None)
        if qwen is not None and hasattr(qwen, "clear_visual_memory"):
            qwen.clear_visual_memory()

    def on_step_begin(self, args, state, control, **kwargs):
        if "model" in kwargs:
            self._clear(kwargs["model"])

    def on_evaluate(self, args, state, control, **kwargs):
        if "model" in kwargs:
            self._clear(kwargs["model"])


def collect_texts(ds, text_field: str) -> List[str]:
    texts = []
    for item in ds:
        text = item.get(text_field, None)
        if isinstance(text, str):
            clean = text.strip()
            if clean:
                texts.append(clean)
    return texts


def collect_vl_records(
    ds,
    image_field: str,
    prompt_field: str,
    answer_field: str,
) -> List[Dict[str, str]]:
    records = []
    for item in ds:
        image_path = item.get(image_field, "")
        prompt = item.get(prompt_field, "")
        answer = item.get(answer_field, "")
        if not (isinstance(image_path, str) and image_path):
            continue
        if not os.path.exists(image_path):
            continue
        if not isinstance(prompt, str) or not prompt.strip():
            continue
        if not isinstance(answer, str) or not answer.strip():
            continue
        records.append(
            {
                "image_path": image_path,
                "prompt": prompt.strip(),
                "answer": answer.strip(),
            }
        )
    return records


def set_trainable_params(model, train_engram: bool, train_visual: bool):
    for _, p in model.named_parameters():
        p.requires_grad = False

    for name, p in model.named_parameters():
        if "engram_layers" in name and train_engram:
            p.requires_grad = True
        if "visual_layers" in name and train_visual:
            p.requires_grad = True

    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    rank0_print(f"Trainable param tensors: {len(trainable)}")
    if len(trainable) == 0:
        raise RuntimeError("没有可训练参数，请检查阶段配置。")


def set_stage_runtime_flags(stage_name: str):
    if stage_name == "stage1_text_base":
        set_skip_engram(False)
        set_skip_visual_engram(True)
        set_memory_update_enabled(False)
    elif stage_name == "stage2_visual_adapter":
        set_skip_engram(True)
        set_skip_visual_engram(False)
        set_memory_update_enabled(True)
    elif stage_name in {"stage3_joint_mm", "stage3_joint_text_replay"}:
        set_skip_engram(False)
        set_skip_visual_engram(False)
        set_memory_update_enabled(True)
    else:
        set_skip_engram(False)
        set_skip_visual_engram(False)
        set_memory_update_enabled(False)


def clone_training_args(args: TrainingArguments, out_dir: str, max_steps: int, lr: float):
    phase_args = copy.deepcopy(args)
    phase_args.output_dir = out_dir
    phase_args.max_steps = max_steps
    phase_args.num_train_epochs = 1
    phase_args.learning_rate = lr
    phase_args.remove_unused_columns = False
    return phase_args


def run_phase_trainer(
    stage_name: str,
    model,
    tokenizer,
    train_dataset,
    eval_dataset,
    data_collator,
    training_args: TrainingArguments,
):
    callbacks = [GlobalStepCallback(), ClearVisualMemoryCallback()]
    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset if len(eval_dataset) > 0 else None,
        data_collator=data_collator,
        callbacks=callbacks,
    )
    rank0_print(f"========== {stage_name} | steps={training_args.max_steps} ==========")
    trainer.train()
    trainer.save_state()
    trainer.save_model(training_args.output_dir)
    return trainer.model


@torch.no_grad()
def run_stage4_online_eval(
    model,
    tokenizer,
    vl_eval_records: List[Dict[str, str]],
    max_length: int,
    image_size: int,
    eval_samples: int,
    device: torch.device,
):
    if len(vl_eval_records) == 0:
        rank0_print("Stage4 跳过：没有可用的多模态评估样本。")
        return

    core = unwrap_model(model)
    core.eval()
    subset = vl_eval_records[: min(eval_samples, len(vl_eval_records))]
    deltas = []

    for item in subset:
        encoded = build_vl_chat_sample(
            tokenizer,
            prompt=item["prompt"],
            answer=item["answer"],
            max_length=max_length,
        )
        input_ids = torch.tensor([encoded["input_ids"]], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids, device=device)
        labels = torch.tensor([encoded["labels"]], dtype=torch.long, device=device)
        pixel_values = load_image_tensor(item["image_path"], image_size).unsqueeze(0).to(device)

        if hasattr(core.model, "clear_visual_memory"):
            core.model.clear_visual_memory()

        # Baseline: no visual memory written.
        set_memory_update_enabled(False)
        out_base = core(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
        )
        base_loss = float(out_base.loss.item())

        # Write memory with image.
        set_memory_update_enabled(True)
        _ = core(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            pixel_values=pixel_values,
            use_cache=False,
        )

        # Query again without image, rely on written memory.
        set_memory_update_enabled(False)
        out_mem = core(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
        )
        mem_loss = float(out_mem.loss.item())
        deltas.append(base_loss - mem_loss)

    if deltas:
        avg_gain = sum(deltas) / len(deltas)
        rank0_print(
            f"Stage4 在线记忆评估: samples={len(deltas)} | avg(base_loss - mem_loss)={avg_gain:.6f}"
        )


def build_optimizer_for_stage3(model, stage_args: StageArguments):
    engram_params, visual_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "engram_layers" in name:
            engram_params.append(p)
        elif "visual_layers" in name:
            visual_params.append(p)
    groups = []
    if engram_params:
        groups.append({"params": engram_params, "lr": stage_args.stage3_lr_engram})
    if visual_params:
        groups.append({"params": visual_params, "lr": stage_args.stage3_lr_visual})
    return groups if groups else None


def run_stage3_joint(
    model,
    tokenizer,
    text_train_ds,
    text_eval_ds,
    vl_train_ds,
    vl_eval_ds,
    collator,
    base_training_args: TrainingArguments,
    stage_args: StageArguments,
):
    mm_steps = int(stage_args.stage3_steps * (1.0 - stage_args.stage3_text_replay_ratio))
    text_steps = max(0, stage_args.stage3_steps - mm_steps)
    mm_steps = max(mm_steps, 1)

    # 3a: multimodal joint steps
    set_stage_runtime_flags("stage3_joint_mm")
    phase3_mm_args = clone_training_args(
        base_training_args,
        out_dir=os.path.join(base_training_args.output_dir, "stage3_joint_mm"),
        max_steps=mm_steps,
        lr=stage_args.stage3_lr_visual,
    )
    opt_groups = build_optimizer_for_stage3(model, stage_args)
    callbacks = [GlobalStepCallback(), ClearVisualMemoryCallback()]
    trainer_mm = Trainer(
        model=model,
        tokenizer=tokenizer,
        args=phase3_mm_args,
        train_dataset=vl_train_ds,
        eval_dataset=vl_eval_ds if len(vl_eval_ds) > 0 else None,
        data_collator=collator,
        callbacks=callbacks,
        optimizers=(torch.optim.AdamW(opt_groups), None) if opt_groups else (None, None),
    )
    rank0_print(f"========== stage3_joint_mm | steps={mm_steps} ==========")
    trainer_mm.train()
    trainer_mm.save_state()
    trainer_mm.save_model(phase3_mm_args.output_dir)
    model = trainer_mm.model

    # 3b: text replay to reduce forgetting
    if text_steps > 0 and len(text_train_ds) > 0:
        set_stage_runtime_flags("stage3_joint_text_replay")
        phase3_text_args = clone_training_args(
            base_training_args,
            out_dir=os.path.join(base_training_args.output_dir, "stage3_joint_text_replay"),
            max_steps=text_steps,
            lr=stage_args.stage3_lr_engram,
        )
        trainer_text = Trainer(
            model=model,
            tokenizer=tokenizer,
            args=phase3_text_args,
            train_dataset=text_train_ds,
            eval_dataset=text_eval_ds if len(text_eval_ds) > 0 else None,
            data_collator=collator,
            callbacks=callbacks,
            optimizers=(torch.optim.AdamW(opt_groups), None) if opt_groups else (None, None),
        )
        rank0_print(f"========== stage3_joint_text_replay | steps={text_steps} ==========")
        trainer_text.train()
        trainer_text.save_state()
        trainer_text.save_model(phase3_text_args.output_dir)
        model = trainer_text.model

    return model


def main():
    global local_rank
    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, StageArguments, TrainingArguments)
    )
    model_args, data_args, stage_args, training_args = parser.parse_args_into_dataclasses()
    local_rank = training_args.local_rank

    if not data_args.text_data_path and not data_args.vl_data_path:
        raise ValueError("至少需要提供 --text_data_path 或 --vl_data_path。")

    rank0_print("Loading tokenizer...")
    tokenizer_name = model_args.tokenizer_name_or_path or model_args.model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    rank0_print("Loading model...")
    config = transformers.AutoConfig.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        trust_remote_code=True,
    )
    config.use_cache = False

    dtype = None
    if model_args.torch_dtype == "bfloat16":
        dtype = torch.bfloat16
    elif model_args.torch_dtype == "float16":
        dtype = torch.float16

    model = EngramQwenVLForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        config=config,
        cache_dir=training_args.cache_dir,
        trust_remote_code=True,
        torch_dtype=dtype,
        attn_implementation="flash_attention_2",
        engram_cfg=EngramConfig(
            tokenizer_name_or_path=tokenizer_name,
            engram_vocab_size=parse_int_list(model_args.engram_vocab_size),
            layer_ids=parse_int_list(model_args.engram_layer_ids),
            n_head_per_ngram=model_args.n_head_per_ngram,
        ),
        visual_cfg=VisualEngramConfig(
            layer_ids=parse_int_list(model_args.visual_layer_ids),
            visual_feature_dim=model_args.visual_feature_dim,
            memory_key_dim=model_args.memory_key_dim,
            memory_capacity=model_args.memory_capacity,
            retrieval_topk=model_args.retrieval_topk,
            retrieval_temperature=model_args.retrieval_temperature,
        ),
    )

    text_train_ds = text_eval_ds = []
    vl_train_ds = vl_eval_ds = []

    if data_args.text_data_path:
        rank0_print(f"Loading text dataset: {data_args.text_data_path}")
        text_ds = load_hf_dataset(data_args.text_data_path)
        texts = collect_texts(text_ds, data_args.text_field)
        t_train_idx, t_eval_idx = split_indices(
            len(texts), eval_ratio=data_args.eval_ratio, seed=training_args.seed
        )
        text_train = [texts[i] for i in t_train_idx]
        text_eval = [texts[i] for i in t_eval_idx]
        text_train_ds = TextMemoryDataset(text_train, tokenizer, training_args.model_max_length)
        text_eval_ds = TextMemoryDataset(text_eval, tokenizer, training_args.model_max_length)
        rank0_print(f"Text samples: train={len(text_train_ds)} eval={len(text_eval_ds)}")

    if data_args.vl_data_path:
        rank0_print(f"Loading VL dataset: {data_args.vl_data_path}")
        vl_ds = load_hf_dataset(data_args.vl_data_path)
        records = collect_vl_records(
            vl_ds,
            image_field=data_args.image_field,
            prompt_field=data_args.prompt_field,
            answer_field=data_args.answer_field,
        )
        v_train_idx, v_eval_idx = split_indices(
            len(records), eval_ratio=data_args.eval_ratio, seed=training_args.seed
        )
        vl_train = [records[i] for i in v_train_idx]
        vl_eval = [records[i] for i in v_eval_idx]
        vl_train_ds = VLMemoryDataset(
            vl_train, tokenizer, training_args.model_max_length, data_args.image_size
        )
        vl_eval_ds = VLMemoryDataset(
            vl_eval, tokenizer, training_args.model_max_length, data_args.image_size
        )
        rank0_print(f"VL samples: train={len(vl_train_ds)} eval={len(vl_eval_ds)}")

    collator = MemoryDataCollator(tokenizer)

    # Stage 1: text engram base
    if stage_args.stage1_steps > 0 and len(text_train_ds) > 0:
        set_trainable_params(model, train_engram=True, train_visual=False)
        set_stage_runtime_flags("stage1_text_base")
        stage1_args = clone_training_args(
            training_args,
            out_dir=os.path.join(training_args.output_dir, "stage1_text_base"),
            max_steps=stage_args.stage1_steps,
            lr=stage_args.stage1_lr,
        )
        model = run_phase_trainer(
            "stage1_text_base",
            model=model,
            tokenizer=tokenizer,
            train_dataset=text_train_ds,
            eval_dataset=text_eval_ds,
            data_collator=collator,
            training_args=stage1_args,
        )

    # Stage 2: visual adapter warmup
    if stage_args.stage2_steps > 0 and len(vl_train_ds) > 0:
        set_trainable_params(model, train_engram=False, train_visual=True)
        set_stage_runtime_flags("stage2_visual_adapter")
        stage2_args = clone_training_args(
            training_args,
            out_dir=os.path.join(training_args.output_dir, "stage2_visual_adapter"),
            max_steps=stage_args.stage2_steps,
            lr=stage_args.stage2_lr,
        )
        model = run_phase_trainer(
            "stage2_visual_adapter",
            model=model,
            tokenizer=tokenizer,
            train_dataset=vl_train_ds,
            eval_dataset=vl_eval_ds,
            data_collator=collator,
            training_args=stage2_args,
        )

    # Stage 3: joint tuning
    if stage_args.stage3_steps > 0 and len(vl_train_ds) > 0:
        set_trainable_params(model, train_engram=True, train_visual=True)
        model = run_stage3_joint(
            model=model,
            tokenizer=tokenizer,
            text_train_ds=text_train_ds,
            text_eval_ds=text_eval_ds,
            vl_train_ds=vl_train_ds,
            vl_eval_ds=vl_eval_ds,
            collator=collator,
            base_training_args=training_args,
            stage_args=stage_args,
        )

    # Stage 4: online memory evaluation
    if stage_args.stage4_enable and len(vl_eval_ds) > 0:
        device = training_args.device
        raw_vl_eval = vl_eval_ds.records if isinstance(vl_eval_ds, VLMemoryDataset) else []
        run_stage4_online_eval(
            model=model,
            tokenizer=tokenizer,
            vl_eval_records=raw_vl_eval,
            max_length=training_args.model_max_length,
            image_size=data_args.image_size,
            eval_samples=stage_args.stage4_eval_samples,
            device=device,
        )

    set_memory_update_enabled(False)
    rank0_print("四阶段训练流程结束。")


if __name__ == "__main__":
    main()
