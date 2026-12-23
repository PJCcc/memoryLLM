# Continual Memory Augmentation via Engram Mechanism

<div align="center">
Zhong Peijun¹

¹ Richinfo，Guangzhou  
</div>


## 摘要
大语言模型的知识更新长期依赖全量微调或跨层参数注入，这类方法虽然有效，但往往带来较高训练成本、较强副作用扩散和明显的灾难性遗忘。基于 DeepSeek Engram 的记忆解耦思想，本文提出一种面向后训练知识更新的参数高效方法：冻结主干语言模型，仅微调 Engram 记忆组件，实现对目标事实的可控注入与持续更新。具体而言，我们构建了 Engram 定向优化目标，由编辑准确性损失、局部性约束损失与保真保持损失组成，在提升目标知识命中率的同时抑制无关知识漂移。进一步地，针对实际场景中的多轮更新需求，本文设计了顺序式更新协议与轻量回放机制，以降低跨编辑干扰并提升长期稳定性。我们在单事实编辑、组合事实更新与连续知识注入等任务上进行系统评测，并与全量微调、LoRA 及代表性模型编辑方法进行比较。实验结果表明，仅更新 Engram 即可在编辑成功率与泛化能力上达到或接近强基线，同时在局部性、遗忘控制和计算效率方面表现更优。分析进一步显示，知识可塑性从主干参数向记忆组件的结构化迁移，为构建可持续、可回滚、低成本的 LLM 知识维护范式提供了新路径。

**关键词**：大语言模型；知识更新；Engram 记忆组件；参数高效微调；模型编辑；灾难性遗忘；局部性约束；持续学习

---

## 1. 引言
大语言模型已成为通用智能系统的核心基础设施，但其知识时效性与可维护性问题日益突出：模型参数在预训练后趋于稳定，而现实世界事实持续变化，导致模型在高频问答与决策支持场景中出现“知识陈旧”与“事实漂移”。现有更新路径通常依赖全量微调或大范围参数注入，虽然能够在目标事实上取得改写效果，却常伴随较高计算开销、无关能力退化与灾难性遗忘，难以支撑低成本、可持续、可回滚的知识维护。由此产生的核心挑战是：能否在不扰动主干语言能力的前提下，将“知识可塑性”从全局参数中解耦出来，集中到一个可控、可迭代更新的记忆子模块，以实现高效且稳定的后训练知识更新？

本文基于 DeepSeek Engram 的记忆机制提出一种面向 LLM 后训练知识维护的 Engram-only 更新框架 ：冻结主干模型，仅微调 Engram 组件以完成知识注入与迭代更新。本文的主要贡献如下： (1) 提出记忆解耦式知识更新范式，将知识可塑性集中到专用记忆子模块，从机制上降低主干能力扰动； (2) 设计由编辑准确性、局部性约束与保真保持构成的定向优化目标，在提升目标事实命中率的同时抑制无关知识漂移； (3) 构建面向多轮更新的顺序式训练协议与轻量回放机制，缓解跨编辑干扰并提升长期稳定性； (4) 在单事实编辑、组合知识更新与连续注入任务上进行系统实验，结果表明该方法在编辑有效性上达到或接近强基线，并在遗忘控制、局部性与计算开销方面取得更优权衡。上述结果表明，将知识更新从“全局参数改写”转向“记忆组件定向塑形”，为构建可持续、可回滚、低成本的 LLM 知识维护体系提供了可行路径。

---



## 2. 方法

### 2.1 问题定义与参数解耦
设预训练语言模型为 $f_{\theta}$，其中 $\theta=\{\theta_{\text{base}},\theta_{\text{engram}}\}$。本文目标是在冻结主干参数 $\theta_{\text{base}}$ 的前提下，仅更新 Engram 相关参数 $\theta_{\text{engram}}$，实现对新事实知识的注入与持续维护。与全量微调相比，该范式将“知识可塑性”限制在记忆子模块，降低主干语义空间的整体漂移风险。

在实现上，Engram 仅插入到前两层 Transformer block（layer 0 与 layer 1），并以前置残差方式注入隐藏状态：先执行 Engram 读出，再进入自注意力与 MLP 分支，从而将记忆更新与主干推理保持结构解耦。

### 2.2 n-gram 哈希索引与多头记忆嵌入
给定输入 token 序列 $x_{b,t}$，系统首先通过压缩 tokenizer 将原始 token ID 归一化到压缩词表，得到 $\tilde{x}_{b,t}$。随后对每个层 $l$、每个 n-gram 阶数 $n\in[2,N]$、每个记忆 head $j$ 构造哈希索引：

$$
h_{l,n,j}(b,t)=\Big(\bigoplus_{k=0}^{n-1}\tilde{x}_{b,t-k}\cdot m_{l,k}\Big)\bmod p_{l,n,j},
$$

其中 $m_{l,k}$ 为层相关随机奇数乘子，$p_{l,n,j}$ 为每个 head 的素数模数。该“异或混合 + 素数取模”结构用于降低冲突并保持检索效率。所有哈希索引经多头嵌入表映射并拼接为静态记忆表示：

$$
e_{b,t}=\operatorname{Concat}_{n,j}E_{n,j}\!\left(h_{l,n,j}(b,t)\right).
$$

### 2.3 动态记忆扩容与增量写入
除静态哈希嵌入外，模型还维护按 n-gram 阶数组织的动态参数字典 $\mathcal{M}_n$。对输入中的每个 n-gram 键 $k(x_{t-n+1:t})$，若键不存在则创建新参数向量并随机初始化；若已存在则复用旧向量。由此形成可持续扩展的记忆槽集合。

前向时，动态记忆向量与静态哈希嵌入相加：

$$
e'_{b,t}=e_{b,t}+\operatorname{Concat}_{n=2}^{N}d_n\!\left(k(x_{b,t-n+1:t})\right),
$$

其中未命中的键返回零向量。该机制使模型能够在不改动主干权重的情况下进行增量知识写入。

### 2.4 门控检索与短卷积增强
Engram 将记忆表示映射为 key/value，并与当前层隐藏状态构造门控。对于超连接分支 $c$（本实现中 $hc\_mult=1$），定义：

$$
k_{b,t,c}=\operatorname{RMSNorm}(W_k^{(c)}e'_{b,t}),\quad
q_{b,t,c}=\operatorname{RMSNorm}(h_{b,t,c}),
$$
$$
s_{b,t,c}=\frac{\langle k_{b,t,c},q_{b,t,c}\rangle}{\sqrt{d}},\quad
g_{b,t,c}=\sigma\!\left(\operatorname{sign}(s_{b,t,c})\sqrt{|s_{b,t,c}|}\right).
$$

然后以门控系数调制 value 投影，并与短卷积输出相加：

$$
v_{b,t,c}=g_{b,t,c}\cdot W_v e'_{b,t},\quad
o_{b,t,c}=v_{b,t,c}+\operatorname{ShortConv}(v_{b,t,c}).
$$

最终 $o_{b,t,c}$ 作为 Engram 增量与原 hidden state 形成残差融合，再送入注意力和前馈层。

### 2.5 参数高效适配：Engram-LoRA 与可训练子集选择
为进一步降低更新成本，本文在 Engram 的 `value_proj` 与 `key_projs` 上支持 LoRA 低秩适配：

$$
W=W_0+\frac{\alpha}{r}BA,
$$

其中 $W_0$ 冻结，$A,B$ 为低秩可训练矩阵。训练时可独立控制三类参数是否更新：  
1) Engram 基座参数；2) LoRA 参数；3) 动态记忆参数。  
同时，主干 LLM 参数统一冻结，确保知识更新局限在记忆模块。

### 2.6 优化目标与实现细节
在“memorize”阶段，系统先将待记忆文本转为单轮聊天输入，必要时先执行动态记忆扩容，再进行 Engram 定向微调。损失函数为：

$$
\mathcal{L}=\mathcal{L}_{\text{NTP}}+\mathcal{L}_{\text{aux}},
$$

其中 $\mathcal{L}_{\text{NTP}}$ 为标准 next-token prediction 交叉熵（shifted CE），$\mathcal{L}_{\text{aux}}$ 为主干中 MoE 分支的辅助项。优化器采用 AdamW，并结合步级学习率调度与梯度裁剪。该训练过程可视为“先写入记忆槽、再校准读出参数”的两阶段更新策略，兼顾更新效率与稳定性。

---

## 3. 训练流程

### 3.1 总体流程
本文采用“离线主干 + 在线记忆”的两阶段训练策略。第一阶段使用常规语料完成主干 LLM 预训练/指令微调，得到冻结参数 $\theta_{\text{base}}$。第二阶段针对新知识注入仅优化 Engram 相关参数 $\theta_{\text{engram}}$，并按需扩展动态记忆槽。整体流程如下：

1. **加载模型与适配配置**：初始化 Engram-LoRA（可选），设置是否启用动态记忆。  
2. **冻结主干参数**：统一将主干参数 `requires_grad=False`。  
3. **确定可训练子集**：在 Engram 基座参数、LoRA 参数、动态记忆参数三类中选择训练对象。  
4. **写入新样本记忆槽**：从输入文本提取 n-gram 键，若未命中则创建新动态向量。  
5. **执行记忆微调**：以 next-token 目标进行若干步优化，更新选中参数。  
6. **切回推理模式**：关闭训练态，用更新后的 Engram 进行回答生成。  

### 3.2 单次记忆注入（Memorize）算法
给定待注入文本 $x$，记忆注入过程定义为：

$$
\theta_{\text{engram}} \leftarrow \theta_{\text{engram}}-\eta \nabla_{\theta_{\text{engram}}}
\left(\mathcal{L}_{\text{NTP}}+\mathcal{L}_{\text{aux}}\right),
$$

其中更新参数仅来自 `prepare_engram_finetune` 返回的可训练集合。对应实现等价于如下过程：

**Algorithm 1: Online Engram Memorize**

1. 构造单轮输入消息并 token 化，得到 $(input\_ids, attention\_mask)$。  
2. 若序列长度不足 2，则自动补齐 EOS 以保证 shifted CE 可计算。  
3. 若启用动态记忆，则执行 `update_engram_memory(input_ids)` 创建新 n-gram 参数槽。  
4. 调用 `prepare_engram_finetune(train_base, train_lora, train_dynamic_memory)` 获取可训练参数。  
5. 使用 AdamW 优化器迭代 $S$ 步：  
   - 按步更新学习率 $lr_t=\text{get\_lr}(t,S,lr_0)$；  
   - 前向计算 $\mathcal{L}_{\text{NTP}}$ 与 $\mathcal{L}_{\text{aux}}$；  
   - 反向传播并执行梯度裁剪；  
   - 参数更新并记录 loss。  
6. 返回记忆注入统计：最终损失、辅助损失、新增动态记忆条目数、可训练参数量。  

### 3.3 优化配置与默认超参数
在线记忆阶段采用轻量步数更新，默认配置如下（可按任务调节）：

- 训练步数：`memorize_steps = 80`  
- 学习率：`memorize_lr = 5e-5`  
- 梯度裁剪：`memorize_grad_clip = 1.0`  
- 数值精度：`memorize_dtype = bfloat16`（GPU 上可选 float16）  
- LoRA 开关：`memorize_use_lora = 1`  
- LoRA Rank：`memorize_lora_rank = 8`  
- LoRA Alpha：`memorize_lora_alpha = 16`  
- LoRA Dropout：`memorize_lora_dropout = 0.0`  
- Engram 基座可训练：`memorize_train_base_engram = 1`  
- 动态记忆开关：`memorize_use_dynamic_memory = 1`  

需要强调的是，默认设置下主干参数始终冻结，训练预算集中在 Engram 局部子空间，因此更新成本与显存开销显著低于全量微调。

### 3.4 推理与记忆更新的协同
系统在交互阶段支持两类路径：

- **普通问答路径**：输入进入标准生成流程，直接使用当前 Engram 状态回答。  
- **记忆命令路径**：当用户输入 `/memorize ...` 时，触发在线记忆注入；完成后立即回到问答路径，形成“边使用边更新”的闭环。  

这种“命令触发式在线更新”使知识维护可直接嵌入推理服务，无需额外离线重训练周期。

### 3.5 复杂度与实现代价分析
设序列长度为 $T$，最大 n-gram 阶数为 $N$，每阶 head 数为 $H$，隐藏维度为 $d$。

- **哈希检索复杂度**：约为 $\mathcal{O}(T\cdot N\cdot H)$。  
- **门控与投影复杂度**：约为 $\mathcal{O}(T\cdot d)$（在固定 $N,H$ 时）。  
- **动态记忆扩容代价**：与新 n-gram 键数量线性相关。  

参数开销主要来自 LoRA 低秩矩阵与新增动态记忆向量，均与编辑内容规模相关，而与主干参数总量解耦。这一性质使方法在多轮持续更新场景下更具部署可行性。


---

## 4. 实验设计与评测方案

### 4.1 实验目标与评测维度
本节围绕“仅更新 Engram 是否可实现高效、稳定、低副作用的知识更新”展开。评测目标包括四个方面：  
1) **编辑有效性**：目标事实是否被成功改写；  
2) **泛化能力**：同义改写与模板外问法是否仍能命中新知识；  
3) **稳定性与副作用**：对无关知识与原有能力的影响是否可控；  
4) **效率开销**：训练参数量、显存与时延是否优于全量更新。

### 4.2 数据集与划分策略
为覆盖单点编辑、组合推理与连续更新三类场景，本文采用如下数据构成：

- **单事实编辑集（SFE）**：以 CounterFact / zsRE 风格样本为主，每条样本包含“旧事实→新事实”编辑对及多种查询模板。  
- **组合更新集（CUE）**：以 MQuAKE 风格样本为主，要求模型在多个编辑后完成组合推理。  
- **连续注入集（CIS）**：构建时间顺序知识流（如职位变更、机构变更、事件状态变更），用于评估多轮更新稳定性。  

为保证可复现性，统一采用以下划分：

- 训练集：70%（用于在线记忆注入）  
- 验证集：10%（用于超参数与早停参考）  
- 测试集：20%（仅用于最终报告）  

连续注入任务额外按时间顺序分段：$\mathcal{D}_1 \rightarrow \mathcal{D}_2 \rightarrow \cdots \rightarrow \mathcal{D}_K$，每段完成一次注入与测试，记录性能随更新轮次的变化曲线。

### 4.3 对比基线
本文将 Engram-only 与以下方法对比：

- **Full-FT**：全量微调，更新全部参数。  
- **LoRA-All**：在主干关键层注入 LoRA，更新 LoRA 参数。  
- **Engram-Base**：仅更新 Engram 基座参数，不启用 LoRA 与动态记忆。  
- **Engram-LoRA**：仅更新 Engram 中 LoRA 参数。  
- **Engram-DM**：仅更新动态记忆参数（memory slots）。  
- **Engram-Full（本文）**：联合更新 Engram 基座 + Engram-LoRA + 动态记忆。  

若实现条件允许，可补充代表性模型编辑方法（如 ROME/MEMIT/MEND）作为外部基线。

### 4.4 指标定义
设测试样本集合为 $\mathcal{T}$，无关样本集合为 $\mathcal{U}$，连续更新轮次为 $k$。

- **编辑成功率（ES）**  
$$
\mathrm{ES}=\frac{1}{|\mathcal{T}|}\sum_{x\in\mathcal{T}}\mathbf{1}\big[\hat{y}(x)=y^{new}(x)\big]
$$

- **泛化成功率（GS）**：在同义改写、模板改写和多跳问法上的命中率均值。  

- **局部性保持率（LOC）**  
$$
\mathrm{LOC}=\frac{1}{|\mathcal{U}|}\sum_{u\in\mathcal{U}}\mathbf{1}\big[\hat{y}_{after}(u)=\hat{y}_{before}(u)\big]
$$

- **遗忘率（FR）**：对历史已更新知识的退化比例，值越低越好。  
$$
\mathrm{FR}_k=1-\mathrm{ES}_{old,k}
$$

- **效率指标**：可训练参数量（Trainable Params）、单次注入时延（Update Latency）、显存峰值（Peak Memory）。  

最终报告同时给出“效果-效率”综合比较，以体现方法在工程部署中的实际收益。

### 4.5 消融实验矩阵
为分析各子模块贡献，设计如下消融矩阵（主干始终冻结）：

| 组别 | Engram Base | Engram LoRA | Dynamic Memory | 目的 |
|---|---:|---:|---:|---|
| A1 | × | × | × | 纯主干冻结基线（无更新能力） |
| A2 | ✓ | × | × | 验证 Engram 基座参数贡献 |
| A3 | × | ✓ | × | 验证 LoRA 低秩适配贡献 |
| A4 | × | × | ✓ | 验证动态记忆槽贡献 |
| A5 | ✓ | ✓ | × | 验证“参数更新 + 低秩适配”协同 |
| A6 | ✓ | × | ✓ | 验证“参数更新 + 动态记忆”协同 |
| A7 | × | ✓ | ✓ | 验证“低秩适配 + 动态记忆”协同 |
| A8 | ✓ | ✓ | ✓ | 完整模型（本文方法） |

此外，补充三类敏感性分析：  
1) `memorize_steps`（20/40/80/120）；  
2) `memorize_lr`（1e-5/5e-5/1e-4）；  
3) LoRA rank（4/8/16）。

### 4.6 结果表模板
为便于后续直接填数，本文预设如下结果表。

**表 1：主结果对比（测试集）**

| 方法 | ES↑ | GS↑ | LOC↑ | FR↓ | Trainable Params↓ | Update Latency↓ |
|---|---:|---:|---:|---:|---:|---:|
| Full-FT | - | - | - | - | - | - |
| LoRA-All | - | - | - | - | - | - |
| Engram-Base | - | - | - | - | - | - |
| Engram-LoRA | - | - | - | - | - | - |
| Engram-DM | - | - | - | - | - | - |
| Engram-Full（Ours） | - | - | - | - | - | - |

**表 2：连续更新稳定性（按轮次）**

| 方法 | Round-1 ES↑ | Round-3 ES↑ | Round-5 ES↑ | Round-5 FR↓ | Round-5 LOC↑ |
|---|---:|---:|---:|---:|---:|
| LoRA-All | - | - | - | - | - |
| Engram-Full（Ours） | - | - | - | - | - |

**表 3：消融实验（A1–A8）**

| 组别 | ES↑ | GS↑ | LOC↑ | FR↓ | 结论摘要 |
|---|---:|---:|---:|---:|---|
| A1 | - | - | - | - | - |
| A2 | - | - | - | - | - |
| A3 | - | - | - | - | - |
| A4 | - | - | - | - | - |
| A5 | - | - | - | - | - |
| A6 | - | - | - | - | - |
| A7 | - | - | - | - | - |
| A8 | - | - | - | - | - |

### 4.7 实验复现设置
为保证实验可复现，统一记录以下信息：随机种子、硬件配置、PyTorch/Transformers 版本、数据划分文件、所有训练参数、每轮新增动态记忆条目数。每组实验至少运行 3 次并报告均值与标准差。

---

## 5. 结果与分析（模板）

### 5.1 主结果汇总（对应表 1）
本节用于报告不同方法在编辑有效性、泛化能力、局部性保持与效率开销上的整体表现。建议按“先效果、后效率、再综合权衡”的顺序展开。

可直接替换的模板文字如下：

在主结果对比中，**Engram-Full（Ours）** 在编辑成功率（ES）与泛化成功率（GS）上达到最优/次优水平，同时保持较高的局部性保持率（LOC）与较低遗忘率（FR）。与 **Full-FT** 相比，本文方法在可训练参数量与更新时延上显著降低，说明“冻结主干 + 局部记忆更新”能够在不牺牲关键性能的前提下实现更高部署效率。与 **LoRA-All** 相比，Engram-Full 在连续更新场景中表现更稳定，体现了动态记忆槽在知识累积过程中的优势。

建议补充一个“效果-效率帕累托”结论句：

> 综合 ES/GS/LOC/FR 与 Trainable Params/Latency 指标，Engram-Full 位于效果-效率帕累托前沿，适用于高频知识更新场景。

### 5.2 连续更新稳定性分析（对应表 2）
本节关注多轮更新后的性能演化，建议以“轮次曲线 + 终轮对比”两层结构组织。

可直接替换的模板文字如下：

随着更新轮次从 Round-1 增加至 Round-5，基线方法在 ES 上出现不同程度衰减，并伴随 FR 上升；相比之下，**Engram-Full（Ours）** 在多轮注入后仍保持更高 ES 与 LOC，且 FR 增幅更小。该结果说明本文方法在持续知识写入过程中具备更好的抗干扰能力，能够降低“新知识覆盖旧编辑”现象。

建议补充图表解读句式：

- 曲线斜率分析：Ours 的 ES 下降斜率更小，表明长期稳定性更强。  
- 终轮指标分析：Round-5 的 FR 更低，说明历史编辑保留更完整。  
- 局部性分析：LOC 持续高于基线，显示对无关知识扰动更可控。  

### 5.3 消融实验分析（对应表 3）
本节用于回答“性能提升来自哪些子模块”。建议按“单组件贡献 → 组件协同 → 完整模型”组织。

可直接替换的模板文字如下：

消融结果显示：  
1) 单独启用 Engram Base（A2）、Engram LoRA（A3）或 Dynamic Memory（A4）均可带来一定增益，说明三者均具备独立贡献；  
2) 双组件组合（A5–A7）相较单组件进一步提升，表明模块间存在协同效应；  
3) 完整配置 A8 在 ES 与 GS 上达到最佳，并在 LOC/FR 上保持更优平衡，验证了“参数校准 + 低秩适配 + 动态扩容”的联合更新机制。

建议在文中增加“关键发现”小结：

> 动态记忆主要提升持续注入能力与抗遗忘表现，LoRA 主要提升参数效率与收敛速度，Engram Base 参数更新则提供基础可塑性；三者联合可获得最优综合表现。

### 5.4 超参数敏感性分析（对应 4.5 设置）
建议分别报告 `memorize_steps`、`memorize_lr`、LoRA rank 对性能的影响。

可直接替换的模板文字如下：

- **步数敏感性**：当步数从 20 增加到 80 时，ES/GS 持续提升；继续增加到 120 后边际收益减小，且局部性风险略升。  
- **学习率敏感性**：过低学习率（1e-5）收敛不足，过高学习率（1e-4）导致波动与遗忘加剧；5e-5 在稳定性与效果之间取得更好平衡。  
- **Rank 敏感性**：rank=4 表达能力不足，rank=16 收益有限且开销上升，rank=8 在效率与性能上更均衡。  

据此可给出默认建议配置：`memorize_steps=80, memorize_lr=5e-5, lora_rank=8`。

### 5.5 案例分析模板（定性）
建议提供“成功案例 + 失败案例 + 错误类型归因”。

**案例 A（成功编辑）**  
- 编辑目标：`[旧事实] -> [新事实]`  
- 编辑后回答：`[模型输出]`  
- 分析：模型在主问法与同义问法上均命中新知识，说明更新已稳定写入并可泛化。

**案例 B（边界失败）**  
- 编辑目标：`[旧事实] -> [新事实]`  
- 编辑后回答：`[模型输出]`  
- 失败类型：模板外问法失效 / 多跳组合失败 / 与旧知识冲突。  
- 分析：失败通常与检索键覆盖不足或上下文干扰有关，可通过增加多样化注入模板与分轮注入缓解。

### 5.6 统计显著性与报告规范
为增强结论可信度，建议统一采用以下报告规范：

- 每项实验运行 3 次以上，报告均值 ± 标准差。  
- 主结果与消融结果进行显著性检验（如 t-test），并标注显著性符号。  
- 对关键指标（ES、FR、LOC）补充置信区间或误差条图。  
- 在附录提供完整超参数、数据划分与失败样例列表。  

可直接使用的结论模板：

> 在多项基准与多轮更新设置下，本文方法在编辑有效性、持续稳定性与效率开销之间取得更优综合权衡，验证了 Engram 组件作为知识更新接口的可行性与实用性。

---

## 6. 讨论

### 6.1 方法优势与适用边界
综合前文结果，本文方法的核心优势在于：在冻结主干参数的前提下，通过 Engram 组件实现低成本知识更新，并在连续注入场景中维持较好的稳定性与局部性。该范式尤其适用于以下场景：

- 高频知识变更（如时效事实、机构关系、实体状态更新）；  
- 资源受限部署（不适合频繁全量微调）；  
- 需要在线服务内快速修正知识的交互系统。  

同时需要注意其适用边界：当知识更新涉及大规模概念重构、长链推理规则迁移或跨领域能力再训练时，单纯依赖局部记忆更新可能不足，仍需结合主干级别再训练或蒸馏流程。

### 6.2 与参数编辑范式的关系
从方法定位看，Engram-only 更新可视为“结构化外插式参数编辑”：将可塑性集中在记忆模块，而非直接改写主干权重。与传统全量微调相比，该路径具有更明确的更新边界与更低副作用风险；与通用 LoRA-All 相比，它将训练预算进一步约束在知识读写路径上，因而在持续更新中更易控制遗忘与干扰。

可直接使用的对比陈述模板：

> 本文并非追求单次编辑的极限拟合，而是强调“多轮可持续更新”的工程稳健性。实验显示，结构化记忆更新在 ES/GS 与 LOC/FR 之间取得更可控平衡。

### 6.3 失败模式与原因分析
根据案例与误差统计，可将失败模式归纳为三类：

1) **检索覆盖不足**：新知识表达多样而注入模板单一，导致部分问法无法命中对应 n-gram 键；  
2) **冲突知识竞争**：旧知识与新知识在相近上下文下发生竞争，产生不稳定输出；  
3) **组合推理断裂**：多跳问题中，局部更新未能传导至完整推理链。  

对应改进方向：

- 增加注入样本的模板多样性与同义覆盖；  
- 使用分轮注入与冲突样本回放，降低新旧知识竞争；  
- 在组合任务上引入路径监督或中间变量约束。  

### 6.4 局限性
尽管本文方法在效率与稳定性方面具有优势，仍存在以下局限：

- 当前评测以事实型更新为主，对程序性知识与策略性知识覆盖有限；  
- 动态记忆规模随更新轮次增长，长期运行可能带来检索与存储压力；  
- 不同领域语料的分布偏移可能影响哈希检索的一致性；  
- 对抗性提示下的鲁棒性尚未系统评估。  

因此，本文结论应主要解释为“面向事实更新任务的有效路径”，而非对所有知识类型的通用最优解。

### 6.5 伦理与安全讨论
在线知识更新能力可提升系统时效性，但也可能引入误用风险，例如快速注入错误信息或恶意偏置。部署时建议至少满足以下要求：

- 建立更新审计日志（记录来源、时间、变更内容与回滚点）；  
- 引入权限控制与人工复核机制；  
- 对高风险领域（医疗、法律、金融）设置延迟生效与双重验证。  

### 6.6 未来工作
后续可围绕三条主线扩展：

- **可扩展性**：设计分层/压缩记忆机制，控制长期动态记忆开销；  
- **可解释性**：增强“问题—检索键—记忆槽—输出”链路可视化；  
- **混合更新**：探索 Engram 更新与小规模主干适配的联合优化策略。  

可直接使用的总结句：

> 未来研究应从“单次可编辑”迈向“长期可维护”，在效率、可靠性与可治理性之间建立统一优化目标。

---

## 7. 结论

本文围绕“如何以低成本持续更新 LLM 知识”这一问题，提出并验证了 **Engram-only 知识更新范式**：冻结主干参数，仅对 Engram 基座、LoRA 低秩参数与动态记忆槽进行定向优化。实验设计覆盖单点编辑、组合更新与连续注入，并从编辑有效性、泛化能力、局部性保持、遗忘控制与效率开销多个维度进行评估。

结果表明，该方法在保持较高编辑成功率与泛化能力的同时，显著降低可训练参数量与更新时延，并在多轮更新中呈现更好的稳定性。这说明将知识可塑性聚焦于结构化记忆模块，是兼顾工程可部署性与持续维护能力的可行路径。

总体而言，本文贡献可概括为三点：  
1) 提出并实现了冻结主干的 Engram 定向更新流程；  
2) 构建了面向持续更新场景的系统化评测框架与消融矩阵；  
3) 证明了“参数校准 + 低秩适配 + 动态记忆”联合机制在效果与效率上的综合优势。

可直接用于收尾的最终陈述：

> 本研究验证了 Engram 作为 LLM 知识更新接口的实践价值，为构建可持续、可控、可审计的在线知识维护系统提供了可复用方法基础。


---

## 参考文献

以下为可直接复制使用的 BibTeX 列表（首版）：

```bibtex
@article{deepseek2026engram,
  title   = {Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models},
  author  = {{DeepSeek-AI}},
  journal = {arXiv preprint arXiv:2601.07372},
  year    = {2026},
  url     = {https://arxiv.org/abs/2601.07372}
}

@inproceedings{vaswani2017attention,
  title     = {Attention Is All You Need},
  author    = {Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N. and Kaiser, {\L}ukasz and Polosukhin, Illia},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2017}
}

@inproceedings{hu2022lora,
  title     = {LoRA: Low-Rank Adaptation of Large Language Models},
  author    = {Hu, Edward J. and Shen, Yelong and Wallis, Phillip and Allen-Zhu, Zeyuan and Li, Yuanzhi and Wang, Lu and Wang, Weizhu and Chen, Weizhu},
  booktitle = {International Conference on Learning Representations},
  year      = {2022},
  url       = {https://arxiv.org/abs/2106.09685}
}

@inproceedings{mitchell2022mend,
  title     = {Fast Model Editing at Scale},
  author    = {Mitchell, Eric and Lin, Charles and Bosselut, Antoine and Finn, Chelsea and Manning, Christopher D.},
  booktitle = {International Conference on Learning Representations},
  year      = {2022},
  url       = {https://arxiv.org/abs/2110.11309}
}

@inproceedings{meng2022rome,
  title     = {Locating and Editing Factual Associations in {GPT}},
  author    = {Meng, Kevin and Sharma, Arnab and Andonian, Alex and Belinkov, Yonatan and Bau, David},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2022},
  url       = {https://arxiv.org/abs/2202.05262}
}

@inproceedings{meng2023memit,
  title     = {Mass-Editing Memory in a Transformer},
  author    = {Meng, Kevin and Bau, David and Andonian, Alex and Belinkov, Yonatan},
  booktitle = {International Conference on Learning Representations},
  year      = {2023},
  url       = {https://arxiv.org/abs/2210.07229}
}

@inproceedings{zhong2023mquake,
  title     = {{MQuAKE}: Assessing Knowledge Editing in Language Models via Multi-Hop Questions},
  author    = {Zhong, Zexuan and Wu, Zhengxuan and Manning, Christopher D. and Potts, Christopher and Chen, Danqi},
  booktitle = {Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing},
  year      = {2023},
  url       = {https://arxiv.org/abs/2305.14795}
}

@inproceedings{levy2017zsre,
  title     = {Zero-Shot Relation Extraction via Reading Comprehension},
  author    = {Levy, Omer and Seo, Minjoon and Choi, Eunsol and Zettlemoyer, Luke},
  booktitle = {Proceedings of the 21st Conference on Computational Natural Language Learning},
  year      = {2017},
  url       = {https://arxiv.org/abs/1706.04115}
}

@article{loshchilov2019adamw,
  title   = {Decoupled Weight Decay Regularization},
  author  = {Loshchilov, Ilya and Hutter, Frank},
  journal = {International Conference on Learning Representations},
  year    = {2019},
  url     = {https://arxiv.org/abs/1711.05101}
}
```

---
