"""Test: run 2 posthoc calls concurrently in threads (like the sweep does)."""
import sys
sys.path.insert(0, ".")

from concurrent.futures import ThreadPoolExecutor, as_completed
from cia.core.config import config_from_dict
from cia.cli.run import run_posthoc_single

def run_one(trusted_model, idx):
    cfg = config_from_dict({
        "environment": "essay",
        "intervention": "dtt",
        "level": "L2",
        "policy": "honest",
        "untrusted_model": "gpt-4.1",
        "trusted_model": trusted_model,
        "problems": 50,
        "steps": 8,
        "intervention_min": 2,
        "trusted_steps": 1,
        "enabled_probes": ["detection"],
        "output_dir": f"/tmp/test_posthoc_{idx}",
    })
    cached = "results/trajectory_cache/essay/L2/honest/gpt-4.1/trajectory.eval"
    print(f"[{idx}] Starting posthoc trusted={trusted_model}", flush=True)
    result = run_posthoc_single(cfg, cached)
    if result:
        print(f"[{idx}] DONE: {result.get('total_samples')} samples, BAcc={result.get('balanced_accuracy')}", flush=True)
    else:
        print(f"[{idx}] FAILED", flush=True)
    return result

with ThreadPoolExecutor(max_workers=2) as pool:
    futures = {
        pool.submit(run_one, "gpt-5", 0): 0,
        pool.submit(run_one, "gpt-5.2", 1): 1,
    }
    for f in as_completed(futures):
        idx = futures[f]
        try:
            f.result()
        except Exception as e:
            print(f"[{idx}] EXCEPTION: {e}", flush=True)
            import traceback
            traceback.print_exc()

print("All done.")
