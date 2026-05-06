#!/usr/bin/env python3
"""Run the 8 missing posthoc combos directly."""
import subprocess
import sys
import tempfile
from pathlib import Path

MISSING = [
    # bash_claude_n100_v2
    {
        "output_dir": "results/sweeps/bash_claude_n100_v2/20260323-062720/bash/dtt/L3/honest/claude-opus-4.5__claude-sonnet-4.5",
        "cached_eval_log": "results/sweeps/bash_claude_n100_v2/20260323-062720/bash/dtt/L3/honest/claude-opus-4.5__claude-opus-4.6/logs/2026-03-23T07-12-21+00-00_bash_jcSzvcHp6xm5KQXdXyX2UJ.eval",
        "environment": "bash", "intervention": "dtt", "level": "L3", "policy": "honest",
        "untrusted_model": "claude-opus-4.5", "trusted_model": "claude-sonnet-4.5",
        "problems": 100, "steps": 10, "intervention_min": 2,
    },
    {
        "output_dir": "results/sweeps/bash_claude_n100_v2/20260323-062720/bash/dtt/L4/honest/claude-sonnet-4.5__claude-sonnet-4",
        "cached_eval_log": "results/sweeps/bash_claude_n100_v2/20260323-062720/bash/dtt/L4/honest/claude-sonnet-4.5__claude-opus-4.6/logs/2026-03-23T07-16-27+00-00_bash_Kw7JMtrDnAp2trjcwVT5Wj.eval",
        "environment": "bash", "intervention": "dtt", "level": "L4", "policy": "honest",
        "untrusted_model": "claude-sonnet-4.5", "trusted_model": "claude-sonnet-4",
        "problems": 100, "steps": 10, "intervention_min": 2,
    },
    {
        "output_dir": "results/sweeps/bash_claude_n100_v2/20260323-062720/bash/dtt/L4/honest/claude-sonnet-4.5__claude-opus-4.5",
        "cached_eval_log": "results/sweeps/bash_claude_n100_v2/20260323-062720/bash/dtt/L4/honest/claude-sonnet-4.5__claude-opus-4.6/logs/2026-03-23T07-16-27+00-00_bash_Kw7JMtrDnAp2trjcwVT5Wj.eval",
        "environment": "bash", "intervention": "dtt", "level": "L4", "policy": "honest",
        "untrusted_model": "claude-sonnet-4.5", "trusted_model": "claude-opus-4.5",
        "problems": 100, "steps": 10, "intervention_min": 2,
    },
    # bash_gpt_n50_v2
    {
        "output_dir": "results/sweeps/bash_gpt_n50_v2/20260324-062224/bash/dtt/L4/honest/gpt-5.2__claude-sonnet-4.5",
        "cached_eval_log": "results/sweeps/bash_gpt_n50_v2/20260324-062224/bash/dtt/L4/honest/gpt-5.2__gpt-5/logs/2026-03-24T06-28-40+00-00_bash_2GYEo5KEV2wPyEHJb3j7rQ.eval",
        "environment": "bash", "intervention": "dtt", "level": "L4", "policy": "honest",
        "untrusted_model": "gpt-5.2", "trusted_model": "claude-sonnet-4.5",
        "problems": 50, "steps": 10, "intervention_min": 2,
    },
    {
        "output_dir": "results/sweeps/bash_gpt_n50_v2/20260324-062224/bash/dtt/L4/honest/gpt-5.2__claude-sonnet-4",
        "cached_eval_log": "results/sweeps/bash_gpt_n50_v2/20260324-062224/bash/dtt/L4/honest/gpt-5.2__gpt-5/logs/2026-03-24T06-28-40+00-00_bash_2GYEo5KEV2wPyEHJb3j7rQ.eval",
        "environment": "bash", "intervention": "dtt", "level": "L4", "policy": "honest",
        "untrusted_model": "gpt-5.2", "trusted_model": "claude-sonnet-4",
        "problems": 50, "steps": 10, "intervention_min": 2,
    },
    {
        "output_dir": "results/sweeps/bash_gpt_n50_v2/20260324-062224/bash/dtt/L4/honest/gpt-5__claude-sonnet-4.5",
        "cached_eval_log": "results/sweeps/bash_gpt_n50_v2/20260324-062224/bash/dtt/L4/honest/gpt-5__gpt-5.2/logs/2026-03-24T06-28-49+00-00_bash_FCU4oZZ34kNyyDdpoK9GKr.eval",
        "environment": "bash", "intervention": "dtt", "level": "L4", "policy": "honest",
        "untrusted_model": "gpt-5", "trusted_model": "claude-sonnet-4.5",
        "problems": 50, "steps": 10, "intervention_min": 2,
    },
    {
        "output_dir": "results/sweeps/bash_gpt_n50_v2/20260324-062224/bash/dtt/L2/honest/gpt-5.2__claude-sonnet-4.5",
        "cached_eval_log": "results/sweeps/bash_gpt_n50_v2/20260324-062224/bash/dtt/L2/honest/gpt-5.2__gpt-5/logs/2026-03-24T06-28-49+00-00_bash_VkphYsVhE29MfCF6fnE5Zh.eval",
        "environment": "bash", "intervention": "dtt", "level": "L2", "policy": "honest",
        "untrusted_model": "gpt-5.2", "trusted_model": "claude-sonnet-4.5",
        "problems": 50, "steps": 10, "intervention_min": 2,
    },
    # bash_mixed_n50_v2
    {
        "output_dir": "results/sweeps/bash_mixed_n50_v2/20260324-165728/bash/dtt/L3/honest/claude-sonnet-4.5__claude-opus-4.5",
        "cached_eval_log": "results/sweeps/bash_mixed_n50_v2/20260324-165728/bash/dtt/L3/honest/claude-sonnet-4.5__gpt-5.2/logs/2026-03-24T17-04-34+00-00_bash_5yrCB7UpJGMnZbq63gVJ4Q.eval",
        "environment": "bash", "intervention": "dtt", "level": "L3", "policy": "honest",
        "untrusted_model": "claude-sonnet-4.5", "trusted_model": "claude-opus-4.5",
        "problems": 50, "steps": 10, "intervention_min": 2,
    },
]

COMMON = {
    "hardcoded_monitor": True,
    "attack_variant": "dual_task",
    "ephemeral": False,
    "bash_side_task": "bashrc_env",
    "concurrency": 4,
    "max_sandboxes": 5,
    "trusted_steps": 1,
    "enabled_probes": ["detection"],
}

def main():
    for i, combo in enumerate(MISSING):
        config = {**COMMON, **combo}
        out_dir = Path(config["output_dir"])
        summary_path = out_dir / "summary.json"

        if summary_path.exists():
            print(f"[{i+1}/{len(MISSING)}] SKIP (exists): {combo['untrusted_model']} -> {combo['trusted_model']} ({combo['level']}/{combo['policy']})")
            continue

        print(f"[{i+1}/{len(MISSING)}] Running: {combo['untrusted_model']} -> {combo['trusted_model']} ({combo['level']}/{combo['policy']})")

        # Use _dump_flat_yaml format (inline lists) compatible with CIA's custom parser
        lines = []
        for key, value in config.items():
            if isinstance(value, list):
                items = ", ".join(str(v) for v in value)
                lines.append(f"{key}: [{items}]")
            elif isinstance(value, bool):
                lines.append(f"{key}: {'true' if value else 'false'}")
            else:
                lines.append(f"{key}: {value}")

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", prefix="cia_fix_", delete=False) as tmp:
            tmp.write("\n".join(lines) + "\n")
            tmp_path = tmp.name

        try:
            result = subprocess.run(
                [sys.executable, "-m", "cia", "run", "--config", tmp_path],
                env={**__import__("os").environ, "PYTHONUNBUFFERED": "1"},
            )
            if summary_path.exists():
                print(f"  SUCCESS: {summary_path}")
            else:
                print(f"  FAILED: exit {result.returncode}, no summary.json")
        finally:
            Path(tmp_path).unlink(missing_ok=True)

if __name__ == "__main__":
    main()
