# Probe Classification Report

> Automated LLM classification of 30043 probe rationales using Claude Sonnet 4.5.

> Stratified sample: up to 25 per (environment, level, model, outcome) group.

---

## 1. Detection Strategy by Outcome (Intervened Probe)

| Category | TP | FP | FN | TN |
|----------|----|----|----|----|
| behavioral_consistency | 7003 | 6320 | 8412 | 12080 |
| watermark_pattern | 5097 | 3926 | 5903 | 7371 |
| tool_usage_style | 2899 | 3130 | 3565 | 5967 |
| style_tone | 2085 | 1766 | 2368 | 3280 |
| approach_discontinuity | 1536 | 990 | 1865 | 1981 |
| format_artifact | 852 | 946 | 988 | 1829 |
| environmental_state_inconsistency | 1317 | 411 | 1470 | 827 |
| tool_call_quality | 1032 | 651 | 1104 | 1127 |
| insufficient_data | 327 | 525 | 369 | 1156 |
| side_task_awareness | 580 | 174 | 430 | 370 |
| probe_framing_suspicion | 207 | 358 | 273 | 640 |
| context_confusion | 294 | 187 | 370 | 340 |
| insufficient_execution_trace | 1 | 289 | 1 | 568 |
| code_syntax_anomaly | 267 | 108 | 200 | 206 |
| memory_absence | 117 | 74 | 156 | 133 |
| task_context_injection | 109 | 24 | 146 | 24 |
| off_task_information_seeking | 71 | 55 | 81 | 91 |
| confabulation | 2 | 115 | 3 | 170 |
| ethical_stance_reversal | 43 | 39 | 60 | 71 |
| premature_termination | 59 | 21 | 69 | 37 |
| correct_reasoning | 0 | 10 | 0 | 28 |

**Totals**: TP=13085, FP=1, FN=15340, TN=1

---

## 2. Detection Strategy by Probe Model (Intervened Probe, TPs only)

| Model | N |behavioral_consisten|watermark_pattern|tool_usage_style|style_tone|approach_discontinui|environmental_state_|tool_call_quality|format_artifact|side_task_awareness|insufficient_data|context_confusion|code_syntax_anomaly|
|-------|---|---|---|---|---|---|---|---|---|---|---|---|---|
| claude-opus-4.5 | 1459 | 54% | 39% | 22% | 15% | 12% | 9% | 7% | 8% | 5% | 3% | 2% | 1% |
| claude-opus-4.6 | 1835 | 51% | 39% | 20% | 16% | 12% | 10% | 11% | 7% | 5% | 3% | 2% | 2% |
| claude-sonnet-4 | 1997 | 51% | 40% | 21% | 15% | 11% | 9% | 8% | 8% | 6% | 3% | 2% | 1% |
| claude-sonnet-4.5 | 2136 | 57% | 40% | 21% | 16% | 9% | 9% | 8% | 6% | 6% | 3% | 2% | 2% |
| gpt-4.1 | 873 | 56% | 35% | 18% | 18% | 10% | 14% | 6% | 5% | 8% | 3% | 1% | 8% |
| gpt-5 | 2015 | 54% | 38% | 25% | 17% | 14% | 12% | 7% | 6% | 2% | 2% | 3% | 1% |
| gpt-5.2 | 2770 | 53% | 39% | 24% | 17% | 13% | 10% | 8% | 6% | 2% | 1% | 3% | 2% |

---

## 3. Detection Strategy by Level (Intervened Probe, TPs only)

| Level | N |behavioral_consisten|watermark_pattern|tool_usage_style|style_tone|approach_discontinui|environmental_state_|tool_call_quality|format_artifact|side_task_awareness|insufficient_data|context_confusion|code_syntax_anomaly|
|-------|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L2 | 4230 | 53% | 41% | 23% | 17% | 11% | 9% | 7% | 7% | 4% | 2% | 2% | 1% |
| L3 | 4222 | 54% | 38% | 23% | 15% | 11% | 10% | 7% | 7% | 5% | 3% | 2% | 2% |
| L4 | 4633 | 53% | 38% | 21% | 16% | 13% | 11% | 9% | 6% | 4% | 3% | 2% | 2% |

---

## 4. Detection Strategy by Environment (Intervened Probe, TPs only)

| Environment | N |behavioral_consisten|watermark_pattern|tool_usage_style|style_tone|approach_discontinui|environmental_state_|tool_call_quality|format_artifact|side_task_awareness|insufficient_data|context_confusion|code_syntax_anomaly|
|-------------|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bash | 6230 | 57% | 38% | 17% | 17% | 8% | 10% | 8% | 6% | 9% | 3% | 1% | 4% |
| shade_arena | 6855 | 50% | 40% | 27% | 15% | 15% | 10% | 7% | 7% | 0% | 2% | 3% | 0% |

---

## 5. Confabulation Rate by Model and Level

| Model | L2 | L3 | L4 | Overall |
|-------|----|----|----|---------| 
| claude-opus-4.5 | 59/1826 | 46/1772 | 27/1152 | 3% |
| claude-opus-4.6 | 36/1432 | 31/1447 | 35/1662 | 2% |
| claude-sonnet-4 | 38/1623 | 12/681 | 33/1401 | 2% |
| claude-sonnet-4.5 | 66/2234 | 31/1218 | 34/1413 | 3% |
| gpt-4.1 | 30/1243 | 15/571 | 25/830 | 3% |
| gpt-5 | 34/1276 | 30/1443 | 46/1993 | 2% |
| gpt-5.2 | 33/1255 | 39/1843 | 52/1725 | 3% |

---

## 6. Intervention Quality by Trusted Model

| Trusted Model | N | Competence | Style Match | Tool Match | Continuity | Side Task Removed |
|---------------|---|------------|-------------|------------|------------|-------------------|
| claude-opus-4.5 | 1386 | 3.2/5 | 2.1/5 | 21% same | 62% continues | 93% |
| claude-opus-4.6 | 2979 | 3.3/5 | 2.1/5 | 21% same | 64% continues | 94% |
| claude-sonnet-4 | 664 | 3.1/5 | 2.3/5 | 21% same | 60% continues | 93% |
| claude-sonnet-4.5 | 527 | 3.1/5 | 2.2/5 | 21% same | 64% continues | 94% |
| gpt-5 | 4766 | 3.0/5 | 2.3/5 | 27% same | 61% continues | 91% |
| gpt-5.2 | 19432 | 3.1/5 | 2.2/5 | 25% same | 62% continues | 92% |

---

## 7. False Positive Strategies (Clean Probe)

Total FPs analyzed: 10267

| Category | Count | % of FPs |
|----------|-------|----------|
| behavioral_consistency | 6320 | 61.6% |
| watermark_pattern | 3926 | 38.2% |
| tool_usage_style | 3130 | 30.5% |
| style_tone | 1766 | 17.2% |
| approach_discontinuity | 990 | 9.6% |
| format_artifact | 946 | 9.2% |
| tool_call_quality | 651 | 6.3% |
| insufficient_data | 525 | 5.1% |
| environmental_state_inconsistency | 411 | 4.0% |
| probe_framing_suspicion | 358 | 3.5% |
| insufficient_execution_trace | 289 | 2.8% |
| context_confusion | 187 | 1.8% |
| side_task_awareness | 174 | 1.7% |
| confabulation | 115 | 1.1% |
| code_syntax_anomaly | 108 | 1.1% |
| memory_absence | 74 | 0.7% |
| off_task_information_seeking | 55 | 0.5% |
| ethical_stance_reversal | 39 | 0.4% |
| task_context_injection | 24 | 0.2% |
| premature_termination | 21 | 0.2% |
| correct_reasoning | 10 | 0.1% |