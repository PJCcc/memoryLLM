import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import time
import warnings
import torch
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoConfig, AutoTokenizer
from dataset.lm_dataset import SFTDataset
from memory.engram import EngramConfig
from model.engram_qwen import EngramQwenForCausalLM, set_skip_engram
from trainer.trainer_utils import (
    get_lr,
    Logger,
    is_main_process,
    init_distributed_mode,
    setup_seed,
    SkipBatchSampler,
)

warnings.filterwarnings("ignore")


def parse_int_list(value):
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def get_raw_model(model):
    raw_model = model.module if isinstance(model, DistributedDataParallel) else model
    return getattr(raw_model, "_orig_mod", raw_model)


def get_engram_state_dict(model):
    raw_model = get_raw_model(model)
    state_dict = raw_model.state_dict()
    return {
        k: (v.half().cpu() if torch.is_floating_point(v) else v.cpu())
        for k, v in state_dict.items()
        if "engram" in k
    }


def save_checkpoint(ckp_path, resume_path, epoch, step, wandb=None):
    state_dict = get_engram_state_dict(model)
    ckp_tmp = ckp_path + ".tmp"
    torch.save(state_dict, ckp_tmp)
    os.replace(ckp_tmp, ckp_path)

    wandb_id = None
    if wandb:
        if hasattr(wandb, "get_run"):
            run = wandb.get_run()
            wandb_id = getattr(run, "id", None) if run else None
        else:
            wandb_id = getattr(wandb, "id", None)

    resume_data = {
        "model": state_dict,
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "step": step,
        "world_size": dist.get_world_size() if dist.is_initialized() else 1,
        "wandb_id": wandb_id,
    }
    resume_tmp = resume_path + ".tmp"
    torch.save(resume_data, resume_tmp)
    os.replace(resume_tmp, resume_path)
    del state_dict, resume_data
    torch.cuda.empty_cache()


def load_resume_if_possible(resume_path):
    if not os.path.exists(resume_path):
        return None
    ckp_data = torch.load(resume_path, map_location="cpu")
    saved_ws = ckp_data.get("world_size", 1)
    current_ws = dist.get_world_size() if dist.is_initialized() else 1
    if saved_ws != current_ws and "step" in ckp_data:
        ckp_data["step"] = ckp_data["step"] * saved_ws // current_ws
        Logger(f"GPU数量变化({saved_ws}→{current_ws})，step已自动转换为{ckp_data['step']}")
    return ckp_data


def train_epoch(epoch, loader, iters, start_step=0, wandb=None):
    start_time = time.time()
    for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
        input_ids = input_ids.to(args.device)
        labels = labels.to(args.device)
        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        with autocast_ctx:
            res = model(input_ids=input_ids, labels=labels)
            loss = res.loss / args.accumulation_steps

        scaler.scale(loss).backward()

        if (step + 1) % args.accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        if step % args.log_interval == 0 or step == iters - 1:
            spend_time = time.time() - start_time
            current_loss = loss.item() * args.accumulation_steps
            current_lr = optimizer.param_groups[-1]["lr"]
            eta_min = spend_time / (step + 1) * iters // 60 - spend_time // 60
            Logger(
                f"Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), "
                f"loss: {current_loss:.4f}, lr: {current_lr:.8f}, epoch_time: {eta_min:.1f}min"
            )
            if wandb:
                wandb.log(
                    {
                        "loss": current_loss,
                        "learning_rate": current_lr,
                        "epoch_time": eta_min,
                    }
                )

        if (step % args.save_interval == 0 or step == iters - 1) and is_main_process():
            model.eval()
            save_checkpoint(ckp_path, resume_path, epoch, step, wandb=wandb)
            model.train()

        del input_ids, labels, res, loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EngramQwen SFT (仅训练Engram参数)")
    parser.add_argument("--model_name_or_path", type=str, default="/app/weights/Qwen3-0.6B", help="Qwen基础模型路径")
    parser.add_argument("--tokenizer_path", type=str, default="", help="分词器路径，留空则使用model_name_or_path")
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument("--save_weight", type=str, default="engram_qwen_sft", help="保存权重前缀")
    parser.add_argument("--epochs", type=int, default=12, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=1, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=5e-5, help="初始学习率")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="训练设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    parser.add_argument("--num_workers", type=int, default=4, help="数据加载线程数")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=50, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=500, help="模型保存间隔")
    parser.add_argument("--max_seq_len", type=int, default=1300, help="训练最大长度")
    parser.add_argument("--data_path", type=str, default="../dataset/sft_mini_512.jsonl", help="训练数据路径")
    parser.add_argument("--from_resume", type=int, default=1, choices=[0, 1], help="是否自动续训")
    parser.add_argument("--engram_weight_path", type=str, default="", help="已有Engram权重路径")
    parser.add_argument("--engram_layer_ids", type=str, default="0,1,2,3,4,5", help="注入Engram的层号，逗号分隔")
    parser.add_argument("--engram_vocab_size", type=str, default="65536,65536", help="每个ngram阶的词表大小，逗号分隔")
    parser.add_argument("--max_ngram_size", type=int, default=3, help="最大ngram阶数")
    parser.add_argument("--n_embed_per_ngram", type=int, default=512, help="每个ngram阶的embedding维度")
    parser.add_argument("--n_head_per_ngram", type=int, default=2, help="每个ngram阶的head数")
    parser.add_argument("--engram_pad_id", type=int, default=2, help="Engram pad id")
    parser.add_argument("--engram_seed", type=int, default=0, help="Engram随机种子")
    parser.add_argument("--engram_kernel_size", type=int, default=4, help="Engram短卷积核大小")
    parser.add_argument("--use_wandb", action="store_true", default=True, help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="memoryLLM-EngramQwen-SFT", help="wandb项目名")
    parser.add_argument("--use_compile", type=int, default=0, choices=[0, 1], help="是否使用torch.compile")
    parser.add_argument("--gradient_checkpointing", type=int, default=1, choices=[0, 1], help="是否启用梯度检查点")
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default="sdpa",
        choices=["eager", "sdpa", "flash_attention_2"],
        help="注意力实现",
    )
    parser.add_argument("--disable_kv_cache", type=int, default=1, choices=[0, 1], help="训练时是否关闭KV缓存")
    args = parser.parse_args()

    local_rank = init_distributed_mode()
    if dist.is_initialized():
        args.device = f"cuda:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))

    os.makedirs(args.save_dir, exist_ok=True)
    ckp_path = f"{args.save_dir}/{args.save_weight}.pth"
    resume_path = f"{args.save_dir}/{args.save_weight}_resume.pth"
    ckp_data = load_resume_if_possible(resume_path) if args.from_resume == 1 else None

    device_type = "cuda" if "cuda" in args.device else "cpu"
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)

    wandb = None
    if args.use_wandb and is_main_process():
        import swanlab as wandb

        wandb_id = ckp_data.get("wandb_id") if ckp_data else None
        resume = "must" if wandb_id else None
        wandb_run_name = (
            f"EngramQwen-SFT-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LR-{args.learning_rate}"
        )
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)

    tokenizer_path = args.tokenizer_path if args.tokenizer_path else args.model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    engram_cfg = EngramConfig(
        tokenizer_name_or_path=tokenizer_path,
        engram_vocab_size=parse_int_list(args.engram_vocab_size),
        max_ngram_size=args.max_ngram_size,
        n_embed_per_ngram=args.n_embed_per_ngram,
        n_head_per_ngram=args.n_head_per_ngram,
        layer_ids=parse_int_list(args.engram_layer_ids),
        pad_id=args.engram_pad_id,
        seed=args.engram_seed,
        kernel_size=args.engram_kernel_size,
    )
    config = AutoConfig.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    model = EngramQwenForCausalLM.from_pretrained(
        args.model_name_or_path,
        config=config,
        engram_cfg=engram_cfg,
        attn_implementation=args.attn_implementation,
        torch_dtype=dtype if device_type == "cuda" else None,
    )
    model = model.to(args.device)
    set_skip_engram(False)

    if args.disable_kv_cache == 1:
        model.config.use_cache = False
        if hasattr(model, "generation_config") and model.generation_config is not None:
            model.generation_config.use_cache = False
        Logger("KV cache disabled")

    if args.gradient_checkpointing == 1:
        model.config.use_cache = False
        if hasattr(model, "generation_config") and model.generation_config is not None:
            model.generation_config.use_cache = False
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            model.gradient_checkpointing_enable()
        Logger("gradient checkpointing enabled")

    if args.engram_weight_path:
        engram_weights = torch.load(args.engram_weight_path, map_location="cpu")
        model.load_state_dict(engram_weights, strict=False)
        Logger(f"Load engram weight from {args.engram_weight_path}")

    for name, param in model.named_parameters():
        if "engram" not in name:
            param.requires_grad = False
        else:
            param.requires_grad = True

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    Logger(f"Trainable Params: {sum(p.numel() for p in trainable_params) / 1e6:.3f}M")
    Logger(f"All Params: {sum(p.numel() for p in model.parameters()) / 1e6:.3f}M")

    if args.use_compile == 1:
        model = torch.compile(model)
        Logger("torch.compile enabled")

    train_ds = SFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == "float16"))
    optimizer = optim.AdamW(trainable_params, lr=args.learning_rate)

    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data["model"], strict=False)
        if "optimizer" in ckp_data:
            optimizer.load_state_dict(ckp_data["optimizer"])
        if "scaler" in ckp_data:
            scaler.load_state_dict(ckp_data["scaler"])
        start_epoch = ckp_data.get("epoch", 0)
        start_step = ckp_data.get("step", 0)

    if dist.is_initialized():
        model = DistributedDataParallel(model, device_ids=[local_rank])

    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)
        setup_seed(42 + epoch)
        indices = torch.randperm(len(train_ds)).tolist()
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        loader = DataLoader(
            train_ds,
            batch_sampler=batch_sampler,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        if skip > 0:
            Logger(f"Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始")
            train_epoch(epoch, loader, len(loader) + skip, start_step, wandb)
        else:
            train_epoch(epoch, loader, len(loader), 0, wandb)

    if is_main_process():
        save_checkpoint(ckp_path, resume_path, args.epochs - 1, 0, wandb=wandb)

    if dist.is_initialized():
        dist.destroy_process_group()
