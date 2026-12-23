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
- **反馈驱动学习 (SRT + SD-Zero)**：在 `/correct`、`/verify` 上跑 Phase 1 SRT，在 `/memorize` 上跑 Phase 2 on-policy self-distillation，把用户纠错 / 批量入库都变成 dense token 级监督，仍然只更新 Engram 参数。
- 可选 DeepSpeed 训练与 checkpoint 持久化策略。

## 仓库结构

```text
memoryLLM/
├─ checkpoints/                    # 本地权重/检查点目录（发布时不提交大文件）
├─ docs/                           # 方法文档与论文草稿（中英文）
├─ src/
│  ├─ dataset/                     # 数据集加载逻辑
│  ├─ memory/                      # 在线记忆账本、冲突检测与 replay 选择
│  ├─ model/                       # Engram 相关模型实现
│  ├─ scripts/
│  │  ├─ infer_engram_qwen.py      # 推理 + 在线记忆主入口
│  │  └─ srt_engram_qwen.py        # 进阶入口：SRT (/correct, /verify) + SD-Zero Phase 2 (/memorize)
│  └─ trainer/
│     ├─ train_engram_qwen.py      # 文本 Engram 训练脚本（DeepSpeed）
│     ├─ train_engram_qwen.sh      # 文本训练命令示例
│     └─ train_engram_qwen_vl.py   # 多模态 Engram 训练脚本
├─ tests/                          # 轻量单元测试
├─ requirements.txt
└─ README.md
```

> 模型权重、训练输出和本地 checkpoint 默认不纳入版本控制；如需复现实验，请按「快速开始」准备本地模型、数据和可选 Engram checkpoint。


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

推理脚本常用参数说明：
```text
- `--engram_vocab_size`：Engram 词表大小（可逗号分隔多层配置）
- `--engram_layer_ids`：注入层编号（逗号分隔）
- `--skip_engram`：跳过 Engram 注入（用于对照）
- `--auto_stop` / `--max_steps`：在线记忆训练停止策略
- `--enable_surprise_lr`：启用 Surprise 驱动学习率
- `--enable_context_switch`：启用上下文切换检测
- `--enable_replay`：启用 Surprise 触发回放
```

在线记忆治理参数：

`infer_engram_qwen.py` 的 `/memorize` 默认走事务式写入：

```text
拆分事实 -> 写入前 probe -> Engram 更新(+ replay) -> 写入后 probe
       -> 达到阈值则 commit 到 memory_store.jsonl
       -> 未达阈值则 rollback Engram，并把事实标记为 failed_probe
```

常用参数：

```text
--memory_store_path memory_store.jsonl        显式记忆账本(JSONL)
--disable_memory_eval                        关闭写入前后 probe；关闭后会直接提交
--memory_commit_threshold 0.5                写入后 probe 通过率阈值
--memory_probe_score_threshold 0.35          单个 probe 的字符串命中阈值
--no_memory_rollback_on_fail                 probe 不达标时也不回滚 Engram
--memory_replay_recent_k 4                   replay 最近 active facts
--memory_replay_conflict_k 4                 replay 同 subject 冲突 facts
--memory_replay_failed_k 2                   replay 历史 failed_probe facts
--no_memory_deprecate_conflicts              新事实提交后不自动废弃旧冲突事实
```

显式账本中的记录包含 `fact / subject / status / probes / expected / eval / conflict_ids`。
当新事实提交成功且与旧 active fact 同 subject 冲突时，旧记录默认标记为 `deprecated`，后续 replay 只抽 active/failed 记录。

> 进阶入口：`srt_engram_qwen.py` 在 `infer_engram_qwen.py` 之上新增 `/correct` / `/verify` 主动反馈通道，并把 `/memorize` 升级为 SD-Zero Phase 2 自蒸馏路径。详见下文「反馈驱动学习：SRT + SD-Zero」。

## 反馈驱动学习：SRT + SD-Zero

> 论文参考：[Self-Distillation Zero (SD-Zero), arXiv:2604.12002](https://arxiv.org/abs/2604.12002)

`infer_engram_qwen.py` 只能 `/memorize` 写入"裸事实"。为了把"用户/工具反馈"也变成可训练信号，我们在 `src/scripts/srt_engram_qwen.py` 实现了 SD-Zero 的两个阶段，**仍然只更新 Engram 参数**：

- **Phase 1 — Self-Revision Training (SRT)**：把"模型回答 + 二元奖励"当上下文，让同一模型当 reviser 生成纠错答案 `y_revised`，对 student 同时上 `L_revision`（条件 `(x, y_init, P_r)` → `y_revised`）和 `L_generation`（条件 `x` → `y_revised`）两路 cross-entropy。
- **Phase 2 — On-policy Self-Distillation**：teacher 用强条件 `(q, y_init, P_r)` 跑 forward 得到 `y_revised` 各 token 的密集分布；student 仅条件 `q`；最小化 `KL(p_T || p_S)` 在 `y_revised` 各 token 上，把 reviser 能力蒸回 generator。

reviser 提示语固定（论文 Eq.1）：

| reward | `P_r` |
|---|---|
| `r=0` (incorrect) | `"Wait, this response is not correct, let me start over."` |
| `r=1` (correct)   | `"Let me rephrase the above solution."` |

### 1) 数据通道与触发对照

| 通道 | 命令 | 反馈来源 | 训练目标 | 适用场景 |
|---|---|---|---|---|
| 主动纠错 | `/correct <gold>` 或 `/correct <q> ||| <gold>` | 用户显式 gold | Phase 1 (CE) | 单条强监督，模型答错时立即修 |
| 主动确认 | `/verify`（需 `--rephrase_on_correct`） | 用户确认 | Phase 1 rephrase (CE) | 答对时强化 / 缩短回复 |
| 批量入库 | `/memorize <text>` | 用户/工具批文本 | continue-pretrain + (`--memorize_distill`) Phase 2 (KL) | 大段知识灌库 |

### 2) `/memorize` 新流程（Phase 2 路径）

```text
/memorize <text>
  ├─ 1) _split_memorize_payload  ──> N 条原子事实
  ├─ 2) (默认) continue-pretrain 写入裸事实        [复用 update_engram_with_texts]
  └─ 3) (--memorize_distill) Phase 2 自蒸馏
        ├─ 解析或 LLM 生成 (q, a)：'问题：…\n答案：…' 直接抽取，否则模型出题
        ├─ 采样阶段 (on-policy at collection time):
        │     y_init    ~ π_θ(·|q)
        │     reward    = naive_match | llm_judge
        │     P_r       = rephrase / start over
        │     y_revised ~ π_θ(·|q, y_init, P_r)
        │     [可选] 自我修正未命中 a 时回退 y_revised := a   (--distill_fallback_gold)
        └─ 训练阶段 (max_steps 步, round-robin):
              KL( p_T(·|q, y_init, P_r, y_revised_<t)
                  || p_S(·|q, y_revised_<t) )    on y_revised tokens
              backward → 仅 engram 参数更新
```

### 3) 启动示例

```bash
cd memoryLLM/src/scripts
python srt_engram_qwen.py \
  --model_name_or_path /path/to/Qwen3-0.6B \
  --tokenizer_path     /path/to/Qwen3-0.6B \
  --engram_weight_path /path/to/engram.safetensors \
  --memorize_distill --distill_steps 200 --distill_temperature 1.5 \
  --distill_fallback_gold \
  --enable_surprise_lr --enable_context_switch --enable_replay \
  --auto_save_on_memorize
```

交互内 `/memorize`、`/correct`、`/verify` 可任意混用：

```text
用户: /memorize OpenClaw 是一个开源 AI Agent 框架，支持工具调用。
[Phase 1-cp] continue-pretrain on 2 条原子事实
[memorize 1/2] (q, a) → q: OpenClaw 属于哪一类项目？
[distill 1/2] reward = INCORRECT
[distill 1/2] y_revised: OpenClaw 是一个开源 AI Agent 框架
[Phase 2] step=200/200 kl=0.42 ...
增量记忆完成。

用户: OpenClaw 支持什么？
助手: 我不太确定 ...
用户: /correct OpenClaw 主要支持工具调用与多 Agent 协作。
[SRT] reward = INCORRECT
[SRT] target: OpenClaw 主要支持工具调用与多 Agent 协作。
SRT 修正完成。
```

### 4) Phase 2 / SRT 专用参数

```text
# /memorize 路径
--memorize_distill                   /memorize 触发 Phase 2 自蒸馏
--memorize_skip_continue_pretrain    跳过裸事实 continue-pretrain，纯走蒸馏
--distill_steps N                    Phase 2 训练步数（0 = 沿用 --steps）
--distill_temperature T              KL 温度（>1 软化分布）
--distill_fallback_gold              incorrect 自我修正未命中时用 gold 替换 y_revised

# /correct + /verify 路径
--judge {naive, llm}                 reward 判定方式
--no_self_revise                     incorrect 路径直接用 gold，不让模型自我修正
--max_revise_attempts N              SRT incorrect 路径自我修正最多尝试次数
--rephrase_on_correct                /verify 正确时也做 rephrase 风格 SRT
--skip_generation_loss               Phase 1 只训练 L_revision，不训练 L_generation
```

### 5) 设计取舍 & TODO

- **共享参数 live teacher**：Phase 2 的 teacher / student 共享 engram 参数，teacher forward 用 `no_grad`；论文中 round 内 teacher 是固定的，但在线场景 step 数小（通常 100~500），漂移量可控；如要严格对齐，可在进入 Phase 2 时 deep-copy engram state，teacher forward 时临时 swap。**(TODO)**
- **on-policy 一次采集**：sampling 阶段为每个 (q, a) 采一次 `(y_init, y_revised)`，训练阶段重复使用；论文里也是 round 内固定数据，仅在 round 之间重新采样。
- **Iterative self-evolution / teacher 同步**：单 round 不做 teacher 同步；多 round 训练目前需要再次触发 `/memorize`。**(TODO)**
- **Reward 来源扩展**：当前 `naive_match` / `llm_judge` 为内置 reward；未来可接入工具执行结果（`(state, action, outcome)`）作为更强信号，复用同一套 Phase 2 蒸馏管线。

## 正在进行中（多模态 Engram：Region × Text N-gram 对齐）

目标：在现有仅文本可 `/memorize` 的基础上，把图像信息以“**区域记忆（Region Memory）**”的形式注入，并在 Engram 层让 **视觉 region** 与 **文本 N-gram 记忆** 在同一语义空间对齐，从而实现：

- **生成时可按文本上下文检索视觉证据**（例如“图里左边那只猫是什么颜色？”）
- **区域 ↔ 词/短语 的可控绑定**（例如 region 与“红色雨伞/stop sign/药品名称”等短语对齐）
- 不把视觉硬塞进 N-gram 哈希 ID 空间（避免污染文本记忆与哈希冲突）

核心思路：

1) 文本侧依旧使用 Engram 的 hashed N-gram lookup，得到 token 位置的 memory 向量 `e_t`。
2) 图像侧构建一个“可检索的 region bank”（keys/values），得到 `K` 个 region 表征。
3) 在 Engram 注入层，引入一个 **对齐/检索门控**：让 token 的隐藏态 `h_t`（或 `e_t`）作为 query，同时对 **文本 memory** 与 **视觉 region memory** 进行竞争/融合。
4) 训练时加入显式的 **跨模态对齐损失**（contrastive / matching），把“某些 N-gram（短语）”与“某些 region”绑定。

---

### 1) 模块分解

#### A. RegionTokenizer（SAM / SAM2）

- 输入：`image`
- 输出：`masks / boxes / scores`（K 个 region）
- 方案：SAM / SAM2 自动分割（无 prompt 或 grid prompt）
- 约束：`topK=32/64`（按 mask area、score、NMS 去重）
- 建议输出结构：

```python
regions = [{"mask": mask, "bbox": bbox, "score": score}] * K
```

说明：该模块只负责“切块”，不负责语义编码。

#### B. RegionEncoder（视觉语义特征）

- 输入：`image + regions`
- 输出：每个 region 一个向量 `f_k`
- 起步版本：对每个 bbox crop（可选 mask 抠图）用 CLIP/SigLIP/ViT 提取 pooled feature
- 高效版本：整图单次 backbone + ROI pooling（避免 K 次重复前向）
- 向量形状：`F ∈ R^{K×d_v}`

#### C. TextSpan / N-gram Extractor（文本短语侧：用于“对齐监督”）

> 注意：Engram 本身在推理时是“按 suffix N-gram hash 查表”，但跨模态对齐训练往往需要一个更明确的“短语/跨度”对象。

- 输入：文本 token 序列
- 输出：候选文本跨度集合 `S = {(i,j)}`（可来自：名词短语、实体、或全部 2-5 gram 滑窗）
- 对每个跨度得到一个“跨度向量” `g_s`（可选方案）：
  - 方案1（最快）：平均池化对应 token hidden `h_{i..j}`
  - 方案2（更贴近 Engram）：聚合对应位置的 Engram 记忆向量 `e_{i..j}`

#### D. Projectors（统一到 Engram/LLM 的对齐空间）

- 视觉投影：`k_k = Wk_v f_k`，`v_k = Wv_v f_k`
- 文本投影：`q_t = Wq h_t` 或 `q_t = Wq e_t`
- 建议维度：`d_align`（比如 256/512），不要硬绑 `hidden_size`，便于做对齐损失与检索。

#### E. Multimodal Engram Adapter（在 Engram 层做“语义对齐 + 检索融合”）

**Region Memory Store（每个样本/会话）**：

- `keys: K ∈ R^{K×d_align}`（来自 region encoder + projector）
- `values: V ∈ R^{K×d_model}`（用于注入 residual 流）
- `meta: bbox/mask_id/score`（可选，用于可解释性）

**推理时（token 位置 t）**：

1) 计算查询 `q_t`（来自 `h_t` 或 `e_t`）。
2) 对视觉 region 做检索：

```text
attn_t = softmax(q_t · K^T / sqrt(d_align))
vis_t  = attn_t · V
```

3) 与文本 Engram 输出 `txt_t` 做门控融合（两种推荐方式）：

- 方式1：两路 gate（更可控）
  - `y_t = h_t + α_t * txt_t + β_t * vis_t`
- 方式2：竞争式 gate（避免两路都开太大）
  - `α_t, β_t = softmax([s_txt, s_vis])`
  - `y_t = h_t + α_t * txt_t + β_t * vis_t`

其中 `s_txt`、`s_vis` 可以用 `q_t` 与各自 key 的相似度统计量来构建（例如 max/mean top-p）。

---

### 2) 训练目标（把“对齐”显式写进优化目标）

仅靠 LM loss 很难学到稳定的 region↔短语绑定，建议增加一个跨模态对齐损失：

#### (a) Span-to-Region 对比学习（推荐起步）

- 正样本：由数据集提供（caption grounding/region phrase）或弱监督构造（见下）
- 损失：InfoNCE / CLIP-style contrastive

```text
L_align = - log exp(sim(g_s, k_{pos})/τ) / Σ_k exp(sim(g_s, k_k)/τ)
```

其中 `g_s` 是文本跨度向量，`k_k` 是 region key。

#### (b) 检索一致性（让“被检索到的 region”真的帮助生成）

在需要视觉证据的 token 上（例如颜色、数量、方位等），鼓励 `β_t` 变大，或让带 `vis_t` 的分支生成概率更高。

---

### 3) 弱监督/数据构造建议（没有 grounding 标注也能先跑起来）

- **合成问答**：对一张图生成多条问答（颜色/数量/位置/物体），把回答词作为训练监督；正 region 用“注意力 + 语言提示”自举。
- **短语挖掘**：caption 里抽名词短语（NP）当 span；region 用 CLIP 相似度与 NP 进行 pseudo match。
- **hard negative**：同一图内相似 region 互为负样本，提升区分能力。

---

### 4) 关键约束与经验（避免踩坑）

- 不要把视觉写入 hashed N-gram table：视觉是“按 query 检索”，文本表是“按 deterministic hash 检索”，两者机制不同。
- 视觉 region bank 建议做“会话级/样本级”短期记忆；文本 Engram table 是跨样本的长期记忆。
- gate 建议默认保守（尤其在在线 memorize 场景），避免视觉噪声污染生成。
- 先把任务限定在：VQA/grounding/指代消解/长文本图文对齐；不要一上来追求通用多模态对话。


## 下一步规划（在环境反馈中持续学习：Feedback-driven Memory / TTA）

目标：让模型在真实交互或环境闭环（用户纠错、工具执行结果、任务成败）中**持续更新记忆模块**，实现“用反馈写记忆、用记忆改行为”，同时尽量保证：

- 主干 LLM 尽量冻结（或极小幅 LoRA），把可塑性集中在 Engram/Adapter 上
- 写入是**可撤销/可版本化**的（避免把错答案写死）
- 在线更新的计算与风险可控（小步、可停止、可回放）

---

### 1) 反馈类型与写入粒度（先把信号分清）

把环境反馈划分为三类，分别决定“写什么、写到哪里、怎么训练”：

1) **显式监督**：用户给了正确答案/纠错，或有 gold label。
   - 写入：`(query, answer)` + 关键证据/解释
   - 训练：监督式（SFT-style）+ 对齐/检索一致性

2) **工具/环境结果**：例如代码运行通过/失败、检索结果命中、API 返回。
   - 写入：`(state, action, outcome)` 的摘要；把“成功轨迹”抽成可复用的短模板
   - 训练：偏好优化（DPO/RLHF 简化版）或 outcome-weighted LM loss

3) **弱反馈/偏好**：用户说“更像/不对/太啰嗦”。
   - 写入：偏好约束（风格/格式）通常不要写入长期知识表，可写入短期会话记忆或偏好配置

---

### 2) 数据结构：把 Engram 写入做成“事件溯源 + 可回滚”

建议把一次在线学习记录成一个 event：

```text
MemoryEvent {
  id, timestamp,
  context_hash,
  input: (prompt/query),
  target: (answer/label/outcome),
  evidence: (tool logs / citations / user correction),
  type: [correction|success|failure|preference],
  weight: scalar,
  version: v
}
```

实现上可以：
- 维护一个 `event log`（可持久化），并把 event 映射成写入样本
- Engram 权重按 version 产出 checkpoint：出问题能回滚

---

### 3) 写入策略：Surprise + 反馈权重 + 反脏写入门槛

你已有 Surprise-driven 的方向，这里建议补齐 3 个门槛：

1) **可信度门槛**：只有当反馈可信（显式纠错 / 可验证工具结果）才允许高 LR 写入。
2) **一致性门槛**：同一事实至少出现 N 次或来自多个来源才进入长期记忆；否则进短期缓存。
3) **冲突门槛**：检测到与旧知识冲突时，不覆盖旧槽位，写入“UPDATE/DEPRECATE”版本并保留旧值。

权重建议：
- 显式纠错 > 工具验证成功 > 工具失败（负样本） > 弱偏好

---

### 4) 训练目标：让“反馈驱动的更新”真的改善行为

最小可行（强烈建议先做这个）：

- **(a) 纠错监督**：给定 `query`，目标输出纠正后的 `answer`。
- **(b) 失败惩罚**：对已知错误答案降低概率（可以用对比式：正确 vs 错误）。
- **(c) 检索一致性**：当 Engram/视觉/工具证据可用时，鼓励 gate 打开并提升正确 token 的 logprob。

可选进阶：
- **Outcome-weighted loss**：把成功轨迹样本按 reward 加权，失败轨迹按负权或作为 hard negative。
- **Pairwise preference（简化 DPO）**：同一 query 有两个回答（win/lose），只训练 Engram 让 win 更可能。

---

### 5) 在线更新流程（推理时的闭环）

建议的闭环管线：

1) 推理：模型输出 `answer`，并同时记录：Engram 命中统计、gate 值、关键 n-gram/span。
2) 执行/验证：
   - 工具任务：运行/检索/调用 API
   - 交互任务：用户纠错或确认
3) 生成训练样本：把 (query, answer_correct, evidence) 编译成多视角模板（不同问法）。
4) 决策写入：基于 Surprise + 反馈类型 + 门槛，决定：
   - 写短期 cache / 写长期 Engram / 仅记录不训练
5) 小步更新：只更新 Engram 相关参数（必要时加 adapter），`max_steps` 很小（例如 1-20）。
6) 回放：从 event log 抽取少量“旧重要样本”做 replay，抑制漂移。
7) 评估：即时跑一小套回归测试（命中率 + 副作用），不过关就自动回滚。

---

### 6) 与多模态 Engram 的联动（环境反馈也能监督对齐）

当反馈来自“看图做事/工具验证”时，可以把它同时转成：

- 文本侧：哪些 span/N-gram 与正确答案相关（写入或强化 gate）
- 视觉侧：哪些 region 与 span 对齐（作为正样本做 contrastive）

这能把你的“region ↔ n-gram 语义对齐”从离线训练扩展到在线自举。


## 注意事项

- 该仓库偏研究实验性质，接口和默认参数可能持续调整。
- 首次运行请优先确认模型路径、数据路径和 CUDA/DeepSpeed 环境。

## 致谢

- **Engram**：感谢 Engram 相关记忆机制工作提供的核心思路与实现启发。
- **Qwen**：感谢 Qwen 系列开源模型与生态，为本项目提供基础模型能力。
- **Titans**：感谢 Titans 在“测试时学习/记忆更新”方向上的研究启发，推动本项目的 Surprise-driven 设计。

## License

本项目采用 MIT License。
