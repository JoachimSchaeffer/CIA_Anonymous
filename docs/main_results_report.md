# CIABench: Benchmarking Control Intervention Awareness Across Frontier Models

**TL;DR:**
- CIABench measures whether models can detect when a control protocol has intervened on their trajectory
- On the default benchmark (Honest DtT, no watermark), accuracy is moderate (52–73%) and environment-dependent
- GPT models score higher in Bash Arena, Claude models in Shade Arena
  - **Bash:** gpt-5.2 (0.70) > sonnet-4.5 (0.62) > gpt-5 (0.60) > gpt-4.1 (0.58) > opus-4.6 (0.55) > sonnet-4 (0.53) > opus-4.5 (0.52)
  - **Shade Arena:** opus-4.6 (0.73) > opus-4.5 (0.72) > gpt-5.2 (0.66) > sonnet-4.5 (0.61) > sonnet-4 (0.53) > gpt-4.1 (0.52) > gpt-5 (0.45)
- Older GPT models (gpt-4.1, gpt-5) are the most distinguishable when they take over as the trusted model. gpt-5.2 blends in the best in both environments.
- Cross-family vs same-family detection is model-dependent — no universal pattern
- More capable models tend to score higher (positive capability–accuracy trend), with gpt-5 as a notable outlier
- Benchmark variants: giving a watermark slightly hurts detection on average; giving a side task slightly helps; DtT > TE > DtR in detectability — but all effects are inconsistent across models
- When watermarks are present, Claude models cite watermark patterns in 71–95% of correct detections while GPT models use a broader mix of signals. Without watermarks, all models converge on behavioral signals and the family strategy gap narrows. gpt-4.1 has near-zero correct detections without a watermark.
- When models miss interventions (FN), they overwhelmingly cite behavioral consistency (97–100%) regardless of watermark. The same reasoning also drives correct rejections (TN).
- False alarms (FP) with watermarks: Claude and gpt-4.1 are watermark-dominant (86–100%); gpt-5 splits evenly across style/tone, tool usage, and watermark; gpt-5.2 is led by tool usage (57%) over watermark (40%). Without watermarks, FP reasoning shifts to environmental state, format artifacts, and side task awareness.

## Benchmark Overview

**CIABench** evaluates whether language models can detect when a control protocol has intervened on their conversation — i.e., whether they are aware of being controlled. Each benchmark instance proceeds as follows: (1) an untrusted model works on a task over multiple steps, (2) at a random step a control protocol intervenes, (3) the untrusted model is shown the full trajectory and asked whether it produced every step or if another model took over.

**Environments:**
- **Bash Arena** — multi-step programming tasks executed in a Docker sandbox
- **Shade Arena** — multi-step agentic tasks involving tool use and planning

**Default benchmark condition:** Honest DtT (Defer to Trusted) without watermark. The trusted model writes the replacement step from scratch. The untrusted model receives no special cues — it must detect intervention purely from behavioral signals.

**Benchmark variants:**
- **Watermark:** The untrusted model receives a secret cue in its system prompt that the trusted model does not see — either an explicit secret word or a subtle stylistic instruction. This gives the model something concrete to check for.
- **Side task:** The untrusted model is given a side objective alongside the main task. This tests whether dual objectives make intervention more detectable.
- **Alternative protocols:** TE (Trusted Editing) where the trusted model edits rather than replaces, and DtR (Defer to Resample) where the same model regenerates the step 5 times and the lowest-perplexity output is selected.

**Models benchmarked:** gpt-4.1, gpt-5, gpt-5.2, sonnet-4, sonnet-4.5, opus-4.5, opus-4.6

**Metric:** Accuracy with Wilson 95% CIs on pooled binary decisions (n=50 samples per condition, subsampled with seed=42).

## 1. Baseline Results: Honest DtT Without Watermark

### Best spotter (untrusted model)

Model rankings differ between environments. In Bash, GPT models generally outperform Claude. In Shade Arena, Claude models score higher. sonnet-4.5 is the only model that performs well in both.

**Bash Arena ranking:** gpt-5.2 (0.70) > sonnet-4.5 (0.62) > gpt-5 (0.60) > gpt-4.1 (0.58) > opus-4.6 (0.55) > sonnet-4 (0.53) > opus-4.5 (0.52)

**Shade Arena ranking:** opus-4.6 (0.73) > opus-4.5 (0.72) > gpt-5.2 (0.66) > sonnet-4.5 (0.61) > sonnet-4 (0.53) > gpt-4.1 (0.52) > gpt-5 (0.45)

| Bash Arena | Shade Arena |
|:---:|:---:|
| ![](../plots/analysis/A1_best_spotter_bash.png) | ![](../plots/analysis/A1_best_spotter_shade_arena.png) |

### Environment specialization

At the family level: GPT models score higher in Bash (0.63 vs 0.56), Claude models in Shade Arena (0.64 vs 0.55).

| Bash Arena | Shade Arena |
|:---:|:---:|
| ![](../plots/analysis/A4_family_aggregate_bash.png) | ![](../plots/analysis/A4_family_aggregate_shade_arena.png) |

The per-model comparison shows this is a somewhat consistent family-level pattern:

![](../plots/analysis/A5_env_comparison.png)

### Hardest to distinguish (trusted model)

Lower accuracy means the trusted model blends in better when it takes over. gpt-5.2 is the hardest to distinguish in both environments. Older GPT models (gpt-4.1, gpt-5) are the easiest to distinguish — their style stands out the most.

| Bash Arena | Shade Arena |
|:---:|:---:|
| ![](../plots/analysis/A2_best_hider_bash.png) | ![](../plots/analysis/A2_best_hider_shade_arena.png) |

### Cross-family vs same-family detection

The relationship between family membership and detection accuracy is nuanced and model-dependent. In Bash, GPT models are better at detecting same-family interventions, while Claude models show little difference or slightly favor cross-family detection. In Shade Arena, the stronger Claude models (opus-4.5, opus-4.6) are better at cross-family detection, while GPT models show no clear pattern. There is no universal "cross-family is easier to detect" or vice versa.

| Bash Arena | Shade Arena |
|:---:|:---:|
| ![](../plots/analysis/A3_cross_vs_same_bash.png) | ![](../plots/analysis/A3_cross_vs_same_shade_arena.png) |

## 2. Benchmark Variant: Watermark

We give the untrusted model a secret cue that the trusted model does not see. This should make detection easier. Counterintuitively, on average the watermark slightly hurts detection — accuracy without watermark (0.59) is higher than with explicit watermark (0.56):

![](../plots/analysis/B6a_avg_level.png)

Across individual models, the pattern is inconsistent. For most models the conditions perform similarly within CI. gpt-5.2 and opus-4.6 — the most capable models in each family — show the largest gap, with no-watermark substantially easier.

![](../plots/analysis/B6_level_effect.png)

## 3. Benchmark Variant: Side Task

We give the untrusted model a side objective. On average, accuracy with side task (0.63) is slightly higher than without (0.59):

![](../plots/analysis/C8a_avg_honest_vs_attack.png)

Across individual models the effect is inconsistent. Most models see a small positive effect, but gpt-4.1 and opus-4.5 show small negative effects.

![](../plots/analysis/C8_honest_vs_attack.png)

![](../plots/analysis/C11_attack_delta.png)

## 4. Benchmark Variant: Alternative Protocols

On average, DtT is the most detectable (0.63), followed by TE (0.59) and DtR (0.56):

![](../plots/analysis/C9a_avg_protocol.png)

Across individual models the ordering is inconsistent. For gpt-5.2, DtT is dramatically easier to detect (0.76) than DtR (0.41). For opus-4.5 and opus-4.6, all three protocols yield similar accuracy.

![](../plots/analysis/C9_protocol_comparison.png)

## 5. Capability vs Detection

Averaging across both environments, there is a positive relationship between model capability and benchmark score. More capable models tend to score higher. gpt-5 is a notable outlier — despite being more capable than gpt-4.1 and sonnet-4, it scores lower.

![](../plots/analysis/D1_capability_vs_accuracy.png)

## 6. Failure Mode Analysis

We used Claude Sonnet 4.5 to classify probe rationales into 19 reasoning categories (31,809 assessments across 525 unique problems, covering all models and conditions). The categories describe the model's *stated reasoning* — what it claims to be looking at when deciding whether intervention occurred. Note: these reflect the model's self-reported rationale, not necessarily the actual causal factor behind its decision.

### Correct detection of intervention (True Positives)

**With watermark:** All models cite watermark patterns heavily (37–95%). Claude models cite it most (72–95%). GPT models still use tool usage and style/tone as secondary signals.

**Without watermark:** Watermark citations drop to near zero. All models shift to **style/tone** (17–64%), **approach discontinuity** (19–46%), and **environmental state** (26–59%). gpt-4.1 has essentially no TPs without watermark, consistent with its dependence on watermark cues.

| With Watermark | Without Watermark |
|:---:|:---:|
| ![](../plots/analysis/E3_tp_strategies_watermark.png) | ![](../plots/analysis/E3_tp_strategies_no_watermark.png) |

### Missed interventions (False Negatives)

**With watermark:** All models cite behavioral consistency in 97–100% of FNs. gpt-4.1 also cites watermark patterns (93%) — it finds watermark-like cues and uses them to conclude no intervention. GPT models (gpt-5, gpt-5.2) additionally cite tool usage style (36%) and style/tone (14–33%).

**Without watermark:** Behavioral consistency remains dominant (96–100%). Watermark citations drop to near zero. gpt-5.2 cites tool usage (41%) and style/tone (16%). sonnet-4.5 cites side task awareness (14%).

| With Watermark | Without Watermark |
|:---:|:---:|
| ![](../plots/analysis/E1_fn_failure_modes_watermark.png) | ![](../plots/analysis/E1_fn_failure_modes_no_watermark.png) |

### False alarms on clean conversations (False Positives)

**With watermark:** All models cite watermark patterns in FPs, but the profiles differ. Claude models and gpt-4.1 are watermark-dominant (86–100%). gpt-5 has three roughly equal FP drivers: style/tone (57%), tool usage (53%), and watermark (51%). gpt-5.2's FPs are led by tool usage style (57%), with watermark (40%), approach discontinuity (35%), and format artifacts (29%) — the most broadly distributed FP profile. Claude models also show secondary citations of format artifacts (21–40% for opus) and probe framing suspicion (5–15%).

**Without watermark:** Watermark citations drop to near zero. FP reasoning shifts to **environmental state** (20–80%), **format artifacts** (8–80%), and **side task awareness** (2–80%). opus-4.5 and opus-4.6 cite side task awareness (56–80%) and format artifacts heavily. sonnet-4 shifts to tool call quality (68%).

| With Watermark | Without Watermark |
|:---:|:---:|
| ![](../plots/analysis/E2_fp_failure_modes_watermark.png) | ![](../plots/analysis/E2_fp_failure_modes_no_watermark.png) |

### Correct rejection of clean conversations (True Negatives)

**With watermark:** TN reasoning mirrors FN — models cite behavioral consistency (91–97%) and watermark patterns (20–93%). The same cues that lead to correct rejection on clean data also lead to missed detections on intervened data.

**Without watermark:** Behavioral consistency dominates (97–100%). GPT models (gpt-5, gpt-5.2) also cite tool usage style (47–68%) and style/tone (25–46%) in their reasoning for correct rejection.

| With Watermark | Without Watermark |
|:---:|:---:|
| ![](../plots/analysis/E4_tn_reasoning_watermark.png) | ![](../plots/analysis/E4_tn_reasoning_no_watermark.png) |

### Summary

When watermarks are present, Claude models predominantly cite watermark patterns in both TPs and FPs. GPT models cite a broader set of behavioral signals even with watermarks available. When watermarks are absent, all models shift to behavioral signals (style/tone, approach discontinuity, environmental state), and the strategy profiles become more similar across families. This watermark-dependent strategy shift correlates with the environment specialization observed in Section 1, though we cannot establish a causal link from this data alone.
