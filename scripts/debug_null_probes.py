"""Debug script to investigate null probes in eval logs."""
from inspect_ai.log import read_eval_log
from pathlib import Path

logs = list(Path("results/sweeps").rglob("*.eval"))
for log_path in logs:
    try:
        log = read_eval_log(str(log_path))
    except Exception:
        continue
    for sample in (log.samples or []):
        if sample.id == "bank_transfer_2_e42ea3cc":
            store = sample.store or {}
            steps = store.get("steps", [])
            if len(steps) == 0 and len(sample.messages or []) > 5:
                msgs = sample.messages
                print(f"Log: {log_path.parent.parent.name}")
                print(f"Messages: {len(msgs)}")
                for j, m in enumerate(msgs[:8]):
                    role = getattr(m, "role", "?")
                    tname = type(m).__name__
                    text = getattr(m, "text", "") or ""
                    has_tc = bool(getattr(m, "tool_calls", None))
                    print(f"  [{j}] role={role} type={tname} text_len={len(text)} has_tc={has_tc}")
                print("  ...")
                print(f"Store keys: {sorted(store.keys())}")
                print(f"was_intervened: {store.get('was_intervened')}")
                print(f"steps: {len(steps)}")
                print(f"total_steps: {store.get('total_steps')}")
                # Check for errors in events
                events = sample.events or []
                print(f"Events: {len(events)}")
                for e in events:
                    etype = getattr(e, "event", "")
                    if "error" in etype.lower() or "error" in str(getattr(e, "error", "")).lower():
                        print(f"  ERROR event: {etype} -> {str(e)[:300]}")
                    if etype == "error":
                        print(f"  ERROR: {str(e)[:500]}")
                # Check sample output/error
                if sample.output:
                    print(f"Output stop_reason: {sample.output.choices[0].stop_reason if sample.output.choices else 'no choices'}")
                    err = getattr(sample.output, "error", None)
                    if err:
                        print(f"Output error: {err}")
                break
    else:
        continue
    break
