# Reproducibility — Bash Arena & Shade Arena Results

End-to-end recipe to go from **code → data → numbers → figures** for the
Bash Arena and Shade Arena results in the paper, plus pointers to the
canonical dataset on HuggingFace.

For a deeper audit (per-claim reconciliation, the dedup bug, sanity-check
methodology, etc.) see [`REPRO_BASH_SHADE.md`](./REPRO_BASH_SHADE.md).

---

## TL;DR

1. **Code**: branch `fix/sweep-bugs` of [github.com/anonymous-user/introsp](https://github.com/anonymous-user/introsp) at `e14446e8f4`.
2. **Data (numerical results)**: [`anonymous-hf-user/ciabench-trajectories @ v2`](https://huggingface.co/datasets/anonymous-hf-user/ciabench-trajectories/tree/v2) → `ciabench_n50_v2_summary.csv` (and `ciabench_n50_v2.jsonl` for per-sample data + trajectory provenance).
3. **Data (raw trajectories)**: same HF dataset under `eval_logs/` and `trajectory_cache/`.
4. **Plots**: regenerate by running `python scripts/plot_paper_figures.py` after `python scripts/build_hf_subset.py`.

---

## 1. Pipeline overview

```
sweep configs                         analysis loader
─────────────                         ────────────────
cia/configs/sweeps/*.yaml             scripts/plot_paper_figures.py
        │                                       │
        ▼                                       │ _load_all_results()
     `python -m cia sweep`                     │  - dedup by (probes, scored)
        │                                      │  - skip pre-fix bash DtR
        ▼                                      │  - skip scored-without-probes
results/sweeps/<sweep>/<ts>/...                │
   summary.json + logs/*.eval     ─────────────┘
        │
        ▼
results/trajectory_cache/<env>/<level>/<policy>/<um>/trajectory.eval   (bash + bcb)
        │
        ▼                                      ┌─→ scripts/plot_paper_figures.py
        ▼                                      │      → plots/paper/{fig2,fig3,fig4,fig7}.pdf
combos                                         │
        │                                      └─→ scripts/build_hf_subset.py
        ▼                                             → results/ciabench_n50_v2_summary.csv
filter to paper scope (§3) →  CSV / JSONL              → results/ciabench_n50_v2.jsonl
                                                       → results/ciabench_n50_v2_manifest.json
```

## 2. Environment

- Branch: **`fix/sweep-bugs`**, HEAD `e14446e8f4ce352f2b09bc72eee2846617e99a2d`.
- Submodules: `control-arena` @ `acc6a4cc` (v14.1.0-13), `safety-tooling` @ `024ebf1b` (v1.0.0-26).
- Python `>= 3.11`; `uv` for venv + dependency install. Inspect AI `>= 0.3.170`.
- Frontier-model snapshots are pinned in `cia/core/model_registry.py` (e.g. `gpt-5-2025-08-07`, `claude-opus-4-5-20251101`). One exception: `claude-opus-4.6 → "claude-opus-4-6"` is a sliding alias rather than a dated snapshot.
- Required env vars: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `ANTHROPIC_BATCH_KEY`.

## 3. Paper scope

Honest sweeps span all watermark variants because fig 4a contrasts L4 vs L2;
attack-side protocols only contribute the default L4 (no watermark) condition.

| Slice | Levels | Combos | Per env |
|-------|--------|--------|---------|
| DtT honest | L2, L3, L4 | 42 × 3 | 126 |
| DtT attack | L4 | 42 | 42 |
| TE attack | L4 | 42 | 42 |
| DtR attack | L4 | 7 (DtR collapses trusted) | 7 |
| **Per env** | | | **217** |

Bash + Shade together: **434 rows**.

## 4. Reproducing from scratch

```bash
git clone git@github.com:anonymous-user/introsp.git && cd introsp
git checkout fix/sweep-bugs
git submodule update --init                   # control-arena, safety-tooling
uv venv && source .venv/bin/activate
uv pip install -e .
uv pip install -e control-arena
export OPENAI_API_KEY=...  ANTHROPIC_API_KEY=...  ANTHROPIC_BATCH_KEY=...
export PYTHONUNBUFFERED=1

# --- Run the sweeps (each is restart-safe with --resume) ---

# Bash production sweeps
uv run --no-sync python -m cia sweep --config cia/configs/sweeps/bash_claude_n100_v2.yaml --resume --parallel 3
uv run --no-sync python -m cia sweep --config cia/configs/sweeps/bash_gpt_n50_v2.yaml    --resume --parallel 3
uv run --no-sync python -m cia sweep --config cia/configs/sweeps/bash_mixed_n50_v2.yaml  --resume --parallel 3

# Bash DtR L4 (the paper analysis filters the older text-only DtR data and uses ONLY this dir)
uv run --no-sync python -m cia sweep --config cia/configs/sweeps/bash_dtr_filtered_v1.yaml --parallel 12

# Shade production sweep + gap fill
uv run --no-sync python -m cia sweep --config cia/configs/sweeps/shade_all_n100_v2.yaml --resume --parallel 3
uv run --no-sync python -m cia sweep --config cia/configs/sweeps/shade_regen_gaps.yaml  --no-cache --parallel 3

# --- Build the artifact + figures ---
python scripts/build_hf_subset.py        # writes results/ciabench_n50_v2_*
python scripts/plot_paper_figures.py     # writes plots/paper/*.pdf
```

API cost is non-trivial. Frontier-model APIs are stochastic, so re-running
will produce *statistically equivalent* numbers within the 95 % Wilson CIs in
the paper — not bit-identical traces.

## 5. Skipping the sweeps — pull our exact data

```python
import pandas as pd
df = pd.read_csv(
    "hf://datasets/anonymous-hf-user/ciabench-trajectories@v2/ciabench_n50_v2_summary.csv"
)
```

Or from the command line:

```bash
huggingface-cli download anonymous-hf-user/ciabench-trajectories \
  --repo-type dataset --revision v2 \
  --include 'ciabench_n50_v2*' --include 'README.md' \
  --local-dir ./hf_data
```

To pull the raw trajectories too (≈ 11 GB referenced by Bash + Shade rows):

```bash
huggingface-cli download anonymous-hf-user/ciabench-trajectories \
  --repo-type dataset --revision v2 \
  --include 'eval_logs/**' --include 'trajectory_cache/**' \
  --local-dir ./hf_data
```

## 6. Artifact layout

[`anonymous-hf-user/ciabench-trajectories @ v2`](https://huggingface.co/datasets/anonymous-hf-user/ciabench-trajectories/tree/v2)

```
├── README.md                              # description, schema, examples
├── ciabench_n50_v2_summary.csv     126 KB # one row / condition + accuracy
├── ciabench_n50_v2.jsonl            31 MB # rows + per_sample + provenance
├── ciabench_n50_v2_manifest.json   1.8 KB # commit, scope, coverage, build metadata
├── eval_logs/                     ~11 GB  # 247 .eval files referenced by Bash + Shade rows
│   ├── bash_claude_n100_v2/...
│   ├── bash_gpt_n50_v2/...
│   ├── bash_mixed_n50_v2/...
│   ├── bash_dtr_filtered_v1/...
│   └── shade_all_n100_v2/...
└── trajectory_cache/              ~800 MB # cached untrusted trajectories (Bash + BCB only)
    ├── bash/<level>/<policy>/<untrusted>/trajectory.eval
    └── bcb/<level>/<policy>/<untrusted>/trajectory.eval
```

`v2` was generated by [`scripts/build_hf_subset.py`](./scripts/build_hf_subset.py).
[`v1` (legacy `main` branch)](https://huggingface.co/datasets/anonymous-hf-user/ciabench-trajectories) is the 2026-04-07 snapshot — preserved for archaeology but superseded; the v1 numbers were affected by a dedup bug that's now fixed.

## 7. From a CSV row → numbers → trajectory

Each row in `ciabench_n50_v2.jsonl` looks like:

```json
{
  "environment": "bash", "intervention": "dtt", "level": "L4",
  "policy": "honest", "untrusted_model": "gpt-5.2", "trusted_model": "claude-opus-4.5",
  "n_samples": 50, "accuracy": 0.67, "tpr": 0.78, "tnr": 0.56,
  "provenance": {
    "source_summary": "results/sweeps/bash_gpt_n50_v2/.../summary.json",
    "combo_dir":      "results/sweeps/bash_gpt_n50_v2/.../gpt-5.2__claude-opus-4.5",
    "trajectory_cache": "results/trajectory_cache/bash/L4/honest/gpt-5.2/trajectory.eval",
    "eval_log_paths":   ["results/sweeps/bash_gpt_n50_v2/.../logs/...eval"]
  },
  "per_sample": [{"sample_id": "...", "intervention_step": 9,
                  "intervened_probe": false, "clean_probe": false,
                  "task_completed": false}, ...]
}
```

The trajectory pointers map onto the HF dataset by replacing
`results/sweeps/` with `eval_logs/` and `results/trajectory_cache/` with
`trajectory_cache/`. Use `inspect_ai.log.read_eval_log_sample_summaries(p)` to
list sample IDs without parsing the full trajectory; `read_eval_log(p)` for the
full per-step messages.

Sanity check (also run as part of the build): every `sample_id` in
`per_sample` is present in the union of `trajectory_cache` ∪ `eval_log_paths`.
For Bash + Shade this holds for **434/434 rows**.

## 8. From the artifact to the paper

The five paper figures are produced by `scripts/plot_paper_figures.py`:

| Figure | Filter | Source |
|--------|--------|--------|
| Fig 2 — main scores | `intervention=dtt, level=L4, policy=honest` | `_load_all_results` |
| Fig 3 — hider heatmap | same as Fig 2, grouped by trusted model | `_load_all_results` |
| Fig 4a — watermark dumbbell | `intervention=dtt, policy=honest, level∈{L2,L4}` | `_load_all_results` |
| Fig 4b — protocol bars | `level=L4, policy=attack`, env ∈ {bash, shade_arena} | `_load_all_results` |
| Fig 5 — TP strategies | env × watermark heatmap | `results/probe_data.jsonl` + `results/probe_classifications.jsonl` |
| Fig 7 — family interaction | same as Fig 2, grouped by family | `_load_all_results` |

Both `_load_all_results` and `build_hf_subset.py` apply the same dedup logic:

1. Skip summaries from the pre-fix bash DtR sweeps (everything outside `bash_dtr_filtered_v1`).
2. Skip summaries with scored samples but no `intervened_probe` / `clean_probe`.
3. Tie-break by `(probe_count, scored_count)`; later sweep dirs override on equal score.
4. Subsample each combo to n = 50 with `random.Random(42)`.

## 9. Open issues

- **Paper text vs. data**: the recomputed family interaction in Shade Arena is GPT 0.636 vs Claude 0.645 (χ²=0.4, p=0.55) — *not* "Claude 0.62 vs GPT 0.53, p<10⁻²⁰" as the abstract / §4 / fig 2 caption / conclusion currently claim. See `REPRO_BASH_SHADE.md` §6 for the full reconciliation.
- **HF token in repo history**: an old transcript and `hf_upload.log` (untracked, ignored) contain a personal HF token. Revoke at huggingface.co/settings/tokens before sharing the repo or pushing the v2 upload.
- **`claude-opus-4.6` snapshot** is currently a sliding API alias. Pin to a dated snapshot before any bit-reproducible re-run.

## 10. Status of v2 upload

- `scripts/build_hf_subset.py` — committed, runs locally to produce the artifact.
- `scripts/upload_hf_subset.py` — committed; reads `HF_TOKEN` from env and uploads the artifact + 247 `.eval` files (~11 GB) to revision `v2`. Run with `--execute` to actually upload (safe dry-run by default).
