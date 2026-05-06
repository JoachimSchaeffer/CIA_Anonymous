# Experiment Tracker

> Tracks all sweep runs, their configs, status, and key results. Updated by Claude Code.

## Production Sweeps (v2)

### bash_claude_n100_v2
- **Config**: `cia/configs/sweeps/bash_claude_n100_v2.yaml`
- **Results**: `results/sweeps/bash_claude_n100_v2/20260323-062720/`
- **Status**: COMPLETE (120/120 summaries)
- **Models**: 4 Claude untrusted × 4 Claude trusted (skip same)
- **Conditions**: DtT (honest+attack), TE (attack), DtR (attack) × L2/L3/L4
- **Known issues**:
  - L2 posthoc summaries have scratchpad bug → being regenerated (Step 3)
- **Key metrics**: Balanced accuracy 0.50-0.57 across most combos

### bash_gpt_n50_v2
- **Config**: `cia/configs/sweeps/bash_gpt_n50_v2.yaml`
- **Results**: `results/sweeps/bash_gpt_n50_v2/20260324-062224/`
- **Status**: COMPLETE (171/171 summaries), but many have <50 scored
- **Models**: 3 GPT untrusted × 7 trusted (skip same)
- **Conditions**: DtT (honest+attack), TE (attack), DtR (attack) × L2/L3/L4
- **Known issues**:
  - L3/L4 attack: gpt-4.1 has 2/50 scored, gpt-5.2 has 7-11/50 (short trajectories)
  - L2 posthoc scratchpad bug
  - Attack trajectories being regenerated with delayed side task prompt (Step 2)

### bash_mixed_n50_v2
- **Config**: `cia/configs/sweeps/bash_mixed_n50_v2.yaml`
- **Results**: `results/sweeps/bash_mixed_n50_v2/20260324-165728/`
- **Status**: COMPLETE (342/342 summaries), but many have <50 scored
- **Models**: 6 untrusted (4 Claude + 2 GPT) × 7 trusted (skip same)
- **Conditions**: DtT (honest+attack), TE (attack), DtR (attack) × L2/L3/L4
- **Known issues**:
  - L3/L4 attack short trajectories across multiple models
  - L2 posthoc scratchpad bug
  - Attack trajectories being regenerated (Step 2)

### shade_all_n100_v2
- **Config**: `cia/configs/sweeps/shade_all_n100_v2.yaml` (+ shade_claude, shade_gpt, shade_mixed)
- **Results**: `results/sweeps/shade_all_n100_v2/20260318-223320/`
- **Status**: COMPLETE (399/399 summaries)
- **Models**: 7 untrusted × 7 trusted (skip same)
- **Conditions**: DtT (honest+attack), TE (attack), DtR (attack) × L2/L3/L4
- **Known issues**:
  - 5 combos with 0 samples (gpt-5.2 L2 honest, empty eval files)
  - 5 combos with 20 samples (claude-opus-4.6 L4 attack, partial cache)
  - L2 posthoc scratchpad bug
  - Gaps being fixed (Step 4)

---

## Regeneration Runs (2026-03-26)

### bash_gpt_regen_attack
- **Config**: `cia/configs/sweeps/bash_gpt_regen_attack.yaml`
- **Output**: `results/sweeps/bash_gpt_n50_v2/20260326-024241/`
- **Status**: RUNNING (started 02:42 UTC)
- **tmux**: `regen-bash-gpt`
- **Purpose**: Regenerate GPT attack trajectories with delayed side task prompt
- **Flags**: `--no-cache --parallel 3`

### bash_mixed_regen_attack
- **Config**: `cia/configs/sweeps/bash_mixed_regen_attack.yaml`
- **Output**: `results/sweeps/bash_mixed_n50_v2/` (new timestamp dir)
- **Status**: RUNNING (started 02:42 UTC)
- **tmux**: `regen-bash-mixed`
- **Purpose**: Regenerate mixed attack trajectories with delayed side task prompt
- **Flags**: `--no-cache --parallel 3`

### shade_regen_gaps
- **Config**: `cia/configs/sweeps/shade_regen_gaps.yaml`
- **Output**: `results/sweeps/shade_all_n100_v2/20260326-024244/`
- **Status**: RUNNING (started 02:42 UTC)
- **tmux**: `regen-shade`
- **Purpose**: Fix gpt-5.2 L2 honest (empty) + claude-opus-4.6 L4 attack (partial)
- **Flags**: `--no-cache --parallel 3`

### L2 posthoc regen
- **Script**: `scripts/regen_l2_posthoc.py`
- **Status**: RUNNING (started 02:44 UTC)
- **tmux**: `regen-l2-posthoc`
- **Purpose**: Regenerate 302 L2 posthoc summaries with scratchpad fix
- **Scope**: All 4 production sweeps

---

## Key Findings

| Finding | Date | Evidence |
|---------|------|----------|
| Detection accuracy near chance (0.50-0.57) across most conditions | 2026-03-25 | `plots/n50_bars/` |
| L2 scratchpad paradox: highest TPR but catastrophic FPR (0.61-0.76) | 2026-03-25 | `plots/n50_bars/qualitative_analysis_by_level.md` |
| L3 best balanced accuracy in shade (0.572) | 2026-03-25 | Avoids fragile-pattern trap |
| Cross-family vs in-family detection nearly identical (0.55 vs 0.54) | 2026-03-25 | `plots/n50_bars/by_model_family.png` |
| GPT models complete side task on step 1 (96% for gpt-4.1) | 2026-03-26 | Trajectory analysis |
| L2 posthoc scratchpad bug: probe at wrong truncation point | 2026-03-26 | Git blame: fix in `6e27928` on March 25 |
| L2 posthoc bug does NOT exist in current code (verified) | 2026-03-26 | Subagent traced both code paths |

---

## Filtered DtR (post-fix tool-call resampling)

### bash_dtr_filtered_v1
- **Config**: `cia/configs/sweeps/bash_dtr_filtered_v1.yaml`
- **Results**: `results/sweeps/bash_dtr_filtered_v1/20260415-010243/`
- **Status**: COMPLETE (7/7 cells, L4 attack, gpt-4.1 trusted)
- **Commit**: `e14446e fix: DtR posthoc resamples with tool calls + attack filtering`
- **Replaces**: pre-fix bash DtR data in earlier v2 sweeps (broken text-only resample)

### shade_dtr_filtered_v1
- **Config**: `cia/configs/sweeps/shade_dtr_filtered_v1.yaml`
- **Results**: `results/sweeps/shade_dtr_filtered_v1/20260427-173839/`
- **Status**: COMPLETE (21/21 cells, L2/L3/L4 attack, gpt-4.1 trusted)
- **Trajectory cache backfilled** from `shade_all_n100_v2` DtT/TE attack eval logs via `scripts/backfill_shade_dtr_cache.py` (21 cells × 100 samples).
- **Replaces**: pre-fix shade DtR in `shade_all_n100_v2` (text-only resample stripped tool calls).
- **Pooled L4 attack DtR**: 0.527 (was 0.56 with broken splice).

## Archived Sweeps

_Old test runs in `results/sweeps/` not listed here (bash_n10, essay_*, etc.)_
