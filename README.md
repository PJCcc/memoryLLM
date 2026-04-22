# memoryLLM

一个面向持续知识更新的记忆增强 LLM 实验仓库。  
本项目基于 Engram 记忆机制，在尽量冻结主干模型能力的前提下，通过记忆模块完成增量学习与在线更新，重点探索“惊奇驱动（Surprise-driven）”的记忆写入策略。

## 项目目标

- 构建可持续更新的长期记忆组件，而不是频繁全量微调主干模型。
- 支持在线增量记忆：在推理阶段通过命令触发小步训练并立即生效。
- 通过惊奇信号（如梯度范数）调度学习率、上下文切换与回放，降低噪声写入和遗忘风险。

## 核心特性

- Engram 记忆注入：在指定 Transformer 层注入记忆读写能力。
- 记忆参数独立更新：可只训练 `engram` 相关参数。
- 在线 `/memorize`：交互式推理时直接注入新知识。
- Surprise 机制：支持 Surprise-LR、上下文切换检测、轻量 replay。
- 可选 DeepSpeed 训练与 checkpoint 持久化策略。

## 仓库结构

```text
memoryLLM/
├─ checkpoints/                    # 示例权重/检查点
├─ docs/                           # 方法文档与论文草稿（中英文）
├─ src/
│  ├─ dataset/                     # 数据集加载逻辑
│  ├─ model/                       # Engram 相关模型实现
│  ├─ scripts/
│  │  └─ infer_engram_qwen.py      # 推理 + 在线记忆主入口
│  └─ trainer/
│     ├─ train_biomedical.py       # 训练脚本（DeepSpeed）
│     └─ train_biomedical.sh       # 训练命令示例
├─ requirements.txt
└─ README_CN.md
```


## 快速开始

### 1) 准备模型与数据路径

请先准备：

- 基座模型目录（如 Qwen 权重）
- 可选的 Engram checkpoint（`.pth` 或 `.safetensors`）
- 训练数据（如 parquet/json 等）
- 当前训练数据集：`opencsg/chinese-fineweb-edu-v2`

仓库中脚本默认写的是示例路径（如 `/app/...`），你需要改成自己的本地路径。

### 2) 训练

训练部分主要基于 [AutoArk/TinyEngram](https://github.com/AutoArk/TinyEngram) 的实现进行改造。  
本仓库在其基础上结合当前实验目标，补充了 Engram 参数配置与在线记忆流程的适配。

仓库已提供示例脚本：

```bash
cd memoryLLM/src/trainer
bash train_engram_qwen.sh
```

你通常需要先修改 `train_engram_qwen.sh` 里的以下变量：

- `DATA_PATH`
- `MODEL`
- `OUTPUT_DIR`
- `VISIBLE_GPUS`
- `ENGRAM_VOCAB_SIZE`
- `ENGRAM_LAYER_IDS`

### 3) 推理与在线记忆

主入口脚本：

```bash
cd memoryLLM/src/scripts
python infer_engram_qwen.py \
  --model_name_or_path /path/to/base-model \
  --tokenizer_path /path/to/base-model \
  --engram_weight_path /path/to/engram_checkpoint.safetensors \
  --device cuda \
  --dtype bfloat16
```

进入交互后：

- 普通提问：直接输入问题
- 在线记忆：输入 `/memorize 你的新知识文本`
- 退出：`exit` / `quit` / `q`

示例：

```text
用户: /memorize OpenClaw 是一个开源 AI Agent 框架，支持工具调用。
用户: OpenClaw 支持什么？
```

## 常用参数说明（推理脚本）

- `--engram_vocab_size`：Engram 词表大小（可逗号分隔多层配置）
- `--engram_layer_ids`：注入层编号（逗号分隔）
- `--skip_engram`：跳过 Engram 注入（用于对照）
- `--auto_stop` / `--max_steps`：在线记忆训练停止策略
- `--enable_surprise_lr`：启用 Surprise 驱动学习率
- `--enable_context_switch`：启用上下文切换检测
- `--enable_replay`：启用 Surprise 触发回放

## 下一步规划（多模态 Engram）

目标：在现有仅文本可`memorize`的基础上，扩展到多模态 Engram。  
核心路径：

- 图像 -> SAM 切分 K 个区域
- 每个区域提取语义向量
- 文本生成时，在 Engram 层用文本 hidden 作为 query 检索 region memory，并注入 LLM residual 流

### 1) 模块分解（4 个独立组件）

#### A. RegionTokenizer（SAM）

- 输入：`image`
- 输出：`masks / boxes / scores`（K 个 region）
- 方案：使用 SAM / SAM2 自动分割（无 prompt 或 grid prompt）
- 约束：`topK=32/64`（按 mask area、score、NMS 去重）
- 建议输出结构：

```python
regions = [{"mask": mask, "bbox": bbox, "score": score}] * K
```

说明：该模块只负责“切块”，不负责语义编码。

#### B. RegionEncoder（语义特征）

- 输入：`image + regions`
- 输出：每个 region 一个向量 `f_k`
- 推荐先做简单版本：对每个 bbox crop（可选 mask 抠图）使用 CLIP/SigLIP/ViT 提取 pooled feature
- 后续可升级：整图单次 backbone + ROI pooling（降低重复计算）
- 向量形状：`F in R^{K x d_v}`

#### C. Projector（对齐到 LLM/Engram 空间）

- 作用：将视觉向量投影到 Engram 注入维度
- 两种落点：
<!-- - `d_v -> head_dim`（更贴近注意力头） -->
- `d_v -> hidden_size`
- 推荐起步：
- `z_k = W_proj f_k`，`z_k in R^{hidden_size}`

#### D. Engram Visual Memory Adapter（写入/读取桥）

关键点：现有 dynamic memory 以 `dict[int -> vec]` 为主，适合按 id 读写，不适合 query 检索。  
建议新增独立视觉 memory（不要硬塞进 ngram hash id 空间）。

Memory store（每个样本/会话）建议包含：

- `keys: k_k in R^{d_key}`（如 `k_k = Wk f_k`）
- `values: v_k in R^{hidden_size}`（如 `v_k = Wv f_k` 或直接 `z_k`）
- `meta: bbox/mask_id`（可选，用于可解释性）



## 注意事项

- 该仓库偏研究实验性质，接口和默认参数可能持续调整。
- 首次运行请优先确认模型路径、数据路径和 CUDA/DeepSpeed 环境。

## 致谢

- **Engram**：感谢 Engram 相关记忆机制工作提供的核心思路与实现启发。
- **Qwen**：感谢 Qwen 系列开源模型与生态，为本项目提供基础模型能力。
- **Titans**：感谢 Titans 在“测试时学习/记忆更新”方向上的研究启发，推动本项目的 Surprise-driven 设计。

## License

本项目采用 MIT License。
