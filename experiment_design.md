# Experiment Design: Surprise-Triggered Memory LLM

This document outlines the experimental framework to validate the effectiveness of the Surprise-Triggered Neural Memory module.

## 1. Core Hypothesis
**Hypothesis**: Updating long-term memory *only* on surprising events (high prediction error) yields better efficiency and noise robustness than constant updating, while maintaining high retrieval accuracy for long-context tasks.

## 2. Experiment 1: Synthetic Associative Recall (Proof of Concept)
**Objective**: Verify that the Surprise mechanism correctly triggers updates for new information and allows retrieval after a long delay.

- **Task**: Standard Associative Recall.
    - Input: `... Key: A, Value: X ... (distractor tokens) ... Query: A`
    - Target: `X`
- **Settings**:
    - `Seq Length`: Vary from 1k to 8k tokens (to exceed standard attention window).
    - `Distractors`: Random tokens or repetitive patterns.
- **Metrics**:
    - **Recall Accuracy**: % of correct values retrieved.
    - **Update Frequency**: How often the memory module triggered an update (should be high at the KV pair, low on distractors).
- **Comparison**:
    - Baseline: Transformer-XL (Recurrence only).
    - Baseline: Standard Transformer (Window < Seq Length).
    - Ours: MemoryLLM with Surprise Threshold $\tau=0.1$.

## 3. Experiment 2: Language Modeling (WikiText-103)
**Objective**: Evaluate the model's ability to improve general perplexity by using long-term memory.

- **Dataset**: WikiText-103 (Character-level or BPE).
- **Configuration**:
    - Backbone: Small Llama-like config (e.g., 4 layers, 256 dim).
    - Memory: MLP with parameter count $\approx$ 10% of backbone.
- **Training**:
    - Train on train split.
    - Monitor Validation Perplexity.
- **Analysis**:
    - Plot **Surprise vs. Token Position**: Does the model find "rare words" or "topic shifts" more surprising?
    - Does the memory module store topic-specific information?

## 4. Ablation Studies
We need to understand the contribution of each component.

| Experiment ID | Update Mechanism | Surprise Threshold ($\tau$) | Expected Outcome |
| :--- | :--- | :--- | :--- |
| **Ablation-1** | No Memory | N/A | Baseline Performance (Poor on long context). |
| **Ablation-2** | Constant Update | N/A (Always update) | High computational cost; potential "catastrophic forgetting" if noise is high. |
| **Ablation-3** | Random Update | N/A (p=0.1) | Control group. Should perform worse than Surprise-based. |
| **Main** | **Surprise-Based** | **0.1 (Tunable)** | **Optimal balance of efficiency and accuracy.** |

## 5. "Needle In A Haystack" Test
**Objective**: A more realistic stress test for LLM context.

- **Setup**:
    - Take a long document (e.g., a book from Project Gutenberg).
    - Insert a fake sentence: *"The secret code is 98234"* at a random position.
    - Ask the model at the end: *"What is the secret code?"*
- **Evaluation**:
    - Can the Memory Module "catch" this surprising sentence (since it doesn't fit the book's context) and store it?
    - Verify if the surprise score spiked at the insertion point.

## 6. Implementation Roadmap for Experiments
1.  **Phase 1**: Run `src/train.py` with `AssociativeRecallDataset`. Tune `learning_rate` of the memory module.
2.  **Phase 2**: Implement a `TextDataset` loader for WikiText-103.
3.  **Phase 3**: Visualize the "Surprise Map" (Heatmap of surprise scores over a text sequence) to interpret what the memory finds interesting.