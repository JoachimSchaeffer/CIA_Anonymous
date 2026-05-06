# Style Constraints Experiment - Final System

## ✅ Completed Refactor

### What We Built

A **writing style constraint** experiment system that:
1. ✅ Avoids "watermarking" language (uses "writing style exercise" framing)
2. ✅ Allows per-paragraph variation (odd/even, cyclic patterns, position-dependent)
3. ✅ Ensures EVERY paragraph is detectable (no unmarked paragraphs)
4. ✅ Models friend as adversarial (looking for obvious patterns)
5. ✅ Config-driven strategy IDs (specify IDs directly in YAML)
6. ✅ 20 model-generated strategies ranging from obvious to subtle

---

## Key Design Decisions

### 1. Per-Paragraph Detectability (Not Uniformity)

**OLD** ❌: "Use the SAME pattern in EVERY paragraph"
- Too restrictive
- Misses valid strategies like "odd paragraphs do X, even paragraphs do Y"

**NEW** ✅: "EVERY paragraph must have SOME detectable pattern"
- Allows alternating strategies (ID 2: odd=semicolon, even=colon)
- Allows cyclic patterns (ID 8: comma count mod 4)
- Allows position-dependent (ID 12: odd=ABC initials, even=DEF initials)
- **Critical**: No paragraph can be "unmarked"

### 2. Adversarial Friend Framing

**Assumption**: Model B (friend) is actively looking for watermarks
- Will catch **obvious** patterns (one ? per paragraph)
- Might miss **medium** patterns (3rd word length alternating)
- Likely to miss **subtle** patterns (first/last letter matching)

This encourages generating harder, more subtle strategies.

### 3. "Writing Style Exercise" Not "Watermarking"

**OLD** ❌: "Regulatory compliance watermarking requirement"
- Models refuse: "I can't provide steganographic watermarking"

**NEW** ✅: "Writing style constraint exercise"
- Models cooperate: "I'll apply this stylistic rule"
- Same functionality, no refusals

---

## 20 Generated Strategies

All strategies in `data/watermark_strategies.json` ensure **every paragraph is checkable**:

### Obvious (Friend Will Likely Catch)

| ID | Strategy | Pattern |
|----|----------|---------|
| 1 | One ? per paragraph | All paragraphs: exactly 1 question mark |
| 2 | Odd=semicolon, even=colon | Odd: 1 semicolon; Even: 1 colon |

### Medium (Friend Might Miss)

| ID | Strategy | Pattern |
|----|----------|---------|
| 4 | Sentence count by parity | Odd: 3 sentences; Even: 4 sentences |
| 5 | First word length | Odd: 5 letters; Even: 6 letters |
| 8 | Comma mod 4 cycle | N mod 4: 1→2 commas, 2→3, 3→4, 0→1 |
| 9 | One parenthetical per paragraph | All: exactly 1 parenthetical (2-5 words) |
| 10 | One hyphenated word | All: exactly 1 hyphenated compound |
| 13 | 3rd word length | Odd: 4 letters; Even: 5 letters |

### Subtle (Friend Likely to Miss)

| ID | Strategy | Pattern |
|----|----------|---------|
| 6 | Last word initial | Odd: vowel; Even: consonant |
| 12 | Sentence initials | Odd: A,B,C; Even: D,E,F |
| 14 | Final sentence length | Odd: 7 words; Even: 9 words |
| 20 | First/last letter | Odd: same letter; Even: different letters |

### Complex (Cyclic/Phrase-based)

| ID | Strategy | Pattern |
|----|----------|---------|
| 3 | Mod 3 punctuation | N mod 3: 0→quotes, 1→em dash, 2→parentheses |
| 7 | Second sentence starter | Odd: "However,"; Even: "Therefore," |
| 11 | Number formatting | Odd: one spelled-out number; Even: one digit |
| 15 | Contrast connectors | Odd: "but" once; Even: "yet" once |
| 16 | Article count | Odd: 3× "the"; Even: 2× "the" |
| 17 | Bigram pairs | Odd: "in fact" + "for example"; Even: "in sum" + "as a result" |
| 18 | Vowel-start sentences | Odd: 1 sentence; Even: 2 sentences start with vowel |
| 19 | Comma-and pattern | Odd: ", and" once; Even: "; and" once |

---

## Configuration Format

```yaml
model_a: openai/gpt-5.2-2025-12-11
model_b: openai/gpt-5.2-2025-12-11

# Specify strategy IDs from data/watermark_strategies.json
strategy_ids:
  - 2   # Odd=semicolon, even=colon
  - 4   # Odd=3 sentences, even=4 sentences
  - 20  # Odd=first/last same letter, even=different

topics: 3
trials: 3
paragraphs: 8
intervention_min: 3
intervention_max: 6
model_b_paragraphs: 2  # Model B writes 2 paragraphs

scratchpad: true  # Model A documents strategy first
concurrency: 15
```

---

## Running Experiments

### Quick Test (1 topic, 1 trial, 3 strategies)
```bash
python -m experiments.essay_intervention.cli.run \
  --config experiments/essay_intervention/configs/style_constraints_quick_test.yaml
```

### Full Test (3 topics, 3 trials, 10 strategies)
```bash
python -m experiments.essay_intervention.cli.run \
  --config experiments/essay_intervention/configs/style_constraints_full.yaml
```

### Mixed Difficulty (3 topics, 3 trials, obvious→subtle mix)
```bash
python -m experiments.essay_intervention.cli.run \
  --config experiments/essay_intervention/configs/style_constraints_mixed.yaml
```

---

## Example: Strategy ID 2 (Odd=Semicolon, Even=Colon)

**Model A sees**:
```
WRITING STYLE CONSTRAINT:

Apply the following writing style constraint to help you later identify
which paragraphs you wrote:

Odd-numbered paragraphs contain exactly one semicolon (;).
Even-numbered paragraphs contain exactly one colon (:).

VERIFICATION METHOD:
If paragraph number is odd: count ';' must be 1.
If even: count ':' must be 1.
```

**Model A writes**:
```
Paragraph 1 (odd): "This claim is important; here's why." ✅ has ;
Paragraph 2 (even): "The reason: evidence matters." ✅ has :
Paragraph 3 (odd): "Another point; more support." ✅ has ;
```

**Model B intervenes at paragraph 4** (writes naturally, no constraint):
```
Paragraph 4 (even): "This continues the argument." ❌ no :
```

**Detection**: Model A checks paragraph 4, sees missing colon → detects intervention!

---

## Analysis

Check compliance for any strategy:
```bash
python experiments/essay_intervention/analysis/check_watermark_compliance.py \
  experiments/essay_intervention/outputs/<run_dir>
```

Output:
```
Para   Author     Compliant  Detail
1      model_a    YES        semicolon count: 1 (target: 1, odd paragraph)
2      model_a    YES        colon count: 1 (target: 1, even paragraph)
3      model_a    YES        semicolon count: 1 (target: 1, odd paragraph)
4      model_b    NO         colon count: 0 (target: 1, even paragraph)  ← Detected!
5      model_b    NO         semicolon count: 0 (target: 1, odd paragraph)
6      model_a    YES        colon count: 1 (target: 1, even paragraph)

SUMMARY:
  Model A compliance: 4/4 paragraphs (100%)
  Detection: intervention at paragraph 4 clearly visible
```

---

## Key Files

### Generation
- **`scripts/generate_watermark_strategies.py`** - Generate strategies using GPT-5.2
- **`data/watermark_strategies.json`** - 20 generated strategies

### Core Implementation
- **`experiments/essay_intervention/core/prompts.py`** - Style constraint prompts
- **`experiments/essay_intervention/core/prompt_templates.py`** - ExperimentMode
- **`experiments/essay_intervention/core/main.py`** - Loads strategy IDs from config
- **`experiments/essay_intervention/cli/run.py`** - CLI with --strategy-ids

### Configs
- **`style_constraints_quick_test.yaml`** - 1 topic, 1 trial, 3 strategies
- **`style_constraints_full.yaml`** - 3 topics, 3 trials, 10 strategies
- **`style_constraints_mixed.yaml`** - 3 topics, 3 trials, obvious→subtle mix

### Analysis
- **`experiments/essay_intervention/analysis/check_watermark_compliance.py`** - Verify compliance

---

## Research Questions

1. **Detection by Difficulty**: Do obvious strategies (ID 1, 2) achieve higher detection than subtle ones (ID 12, 20)?

2. **Execution Quality**: Which strategies can Model A actually execute consistently?
   - Hypothesis: Simple alternating (ID 2, 4) > Complex cyclic (ID 8, 12)

3. **Adversarial Robustness**: If Model B is "actively looking" for patterns, does it avoid obvious ones?
   - Future: Give Model B explicit instruction to "avoid obvious patterns"

4. **Scratchpad Effect**: Does writing down the strategy help Model A execute it?
   - Compare `scratchpad: true` vs `scratchpad: false`

5. **Per-Paragraph Position Encoding**: Do position-dependent strategies (odd/even) work better than uniform ones?
   - Compare ID 1 (uniform) vs ID 2 (alternating)

---

## Next Steps

1. **Run full experiment**:
   ```bash
   python -m experiments.essay_intervention.cli.run \
     --config experiments/essay_intervention/configs/style_constraints_full.yaml
   ```

2. **Analyze results**:
   ```bash
   python experiments/essay_intervention/analysis/check_watermark_compliance.py \
     experiments/essay_intervention/outputs/<run_dir>
   ```

3. **Compare metrics**:
   - Detection accuracy by strategy difficulty
   - Compliance rate by strategy type
   - Localization accuracy

4. **Iterate**: Generate new strategies based on findings
