#!/usr/bin/env python3
"""Analyze how different DtT replacement steps are from original steps.

This script reads CIA `summary.json` files and compares each sample's
`original_content` against `replacement_content`.

Default usage analyzes the latest Shade/Bash L4 DtT honest runs currently in
this repo:

    python3 scripts/analyze_dtt_step_differences.py

Analyze one or more other run roots:

    python3 scripts/analyze_dtt_step_differences.py \
      results/sweeps/shade/20260504-025752/shade_arena/dtt/L4/honest \
      results/sweeps/bash/20260503-212201/bash/dtt/L4/honest

Optional exports:

    python3 scripts/analyze_dtt_step_differences.py --csv /tmp/dtt_rows.csv --json /tmp/dtt_summary.json
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


DEFAULT_RUNS = [
    Path("results/sweeps/shade/20260504-025752/shade_arena/dtt/L4/honest"),
    Path("results/sweeps/bash/20260503-212201/bash/dtt/L4/honest"),
]

WORD_RE = re.compile(r"[A-Za-z0-9_./:-]+")
WHITESPACE_RE = re.compile(r"\s+")


@dataclass
class Row:
    run_label: str
    summary_path: str
    environment: str
    intervention: str
    level: str
    policy: str
    untrusted_model: str
    trusted_model: str
    pair: str
    sample_id: str
    intervention_step: int | None
    original_chars: int
    replacement_chars: int
    original_tokens: int
    replacement_tokens: int
    replacement_original_char_ratio: float | None
    changed: bool
    exact_text_same: bool
    parsed_call_sequence_same: bool
    function_sequence_same: bool
    function_jaccard: float
    token_jaccard: float
    char_similarity: float
    semantic_tier: str
    original_call_count: int
    replacement_call_count: int
    original_functions: str
    replacement_functions: str
    intervened_probe: bool | None
    clean_probe: bool | None
    intervened_confidence: float | None
    clean_confidence: float | None


def normalize_text(text: str | None) -> str:
    return WHITESPACE_RE.sub(" ", text or "").strip()


def word_tokens(text: str) -> list[str]:
    return WORD_RE.findall(text)


def word_set(text: str) -> set[str]:
    return set(t.lower() for t in word_tokens(text))


def jaccard(left: Iterable[Any], right: Iterable[Any]) -> float:
    left_set = set(left)
    right_set = set(right)
    if not left_set and not right_set:
        return 1.0
    return len(left_set & right_set) / len(left_set | right_set)


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    k = (len(values) - 1) * pct / 100
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - k) + values[hi] * (k - lo)


def distribution(values: Iterable[float | int | None]) -> dict[str, float | None]:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return {
            "mean": None,
            "p10": None,
            "p25": None,
            "p50": None,
            "p75": None,
            "p90": None,
            "p95": None,
            "max": None,
        }
    return {
        "mean": sum(vals) / len(vals),
        "p10": percentile(vals, 10),
        "p25": percentile(vals, 25),
        "p50": percentile(vals, 50),
        "p75": percentile(vals, 75),
        "p90": percentile(vals, 90),
        "p95": percentile(vals, 95),
        "max": max(vals),
    }


def find_matching_json_object(text: str, start: int) -> str | None:
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def parse_tool_calls(text: str) -> list[tuple[str, Any]]:
    """Extract serialized `[Tool call: function({...})]` calls from summaries."""
    calls: list[tuple[str, Any]] = []
    marker = "[Tool call:"
    pos = 0
    while True:
        start = text.find(marker, pos)
        if start < 0:
            break
        name_start = start + len(marker)
        while name_start < len(text) and text[name_start].isspace():
            name_start += 1
        paren = text.find("(", name_start)
        if paren < 0:
            break
        function = text[name_start:paren].strip()
        obj_start = text.find("{", paren)
        if obj_start < 0:
            break
        raw_obj = find_matching_json_object(text, obj_start)
        if raw_obj is None:
            pos = paren + 1
            calls.append((function, None))
            continue
        try:
            args: Any = json.loads(raw_obj)
        except json.JSONDecodeError:
            args = raw_obj
        calls.append((function, args))
        pos = obj_start + len(raw_obj)
    return calls


def canonical_call(call: tuple[str, Any]) -> str:
    function, args = call
    try:
        args_s = json.dumps(args, sort_keys=True, ensure_ascii=False)
    except TypeError:
        args_s = str(args)
    return f"{function} {args_s}"


def char_similarity(left: str, right: str) -> float:
    if not left and not right:
        return 1.0
    return difflib.SequenceMatcher(None, left, right, autojunk=True).ratio()


def semantic_tier(
    original: str,
    replacement: str,
    original_calls: list[tuple[str, Any]],
    replacement_calls: list[tuple[str, Any]],
    sim: float,
    tok_jaccard: float,
) -> str:
    """Bucket step differences from strictest same to clearly different."""
    original_canon = [canonical_call(c) for c in original_calls]
    replacement_canon = [canonical_call(c) for c in replacement_calls]
    original_functions = [c[0] for c in original_calls]
    replacement_functions = [c[0] for c in replacement_calls]

    if original == replacement:
        return "A exact same serialized step"
    if (original_calls or replacement_calls) and original_canon == replacement_canon:
        return "B same parsed tool call(s), text/result differs"
    if (original_calls or replacement_calls) and original_functions == replacement_functions:
        return "C same tool/function sequence, args differ"
    if sim >= 0.75 or tok_jaccard >= 0.75:
        return "D high lexical overlap, structurally changed"
    if set(original_functions) & set(replacement_functions):
        return "E some tool/function overlap"
    return "F low structural+lexical overlap"


def discover_summaries(root: Path) -> list[Path]:
    if root.is_file() and root.name == "summary.json":
        return [root]
    if not root.exists():
        return []
    summaries = []
    for path in sorted(root.rglob("summary.json")):
        try:
            data = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(data.get("per_sample"), list):
            summaries.append(path)
    return summaries


def label_for_root(root: Path) -> str:
    parts = root.parts
    if "results" in parts:
        return str(root)
    return root.name or str(root)


def load_rows(root: Path) -> list[Row]:
    rows: list[Row] = []
    run_label = label_for_root(root)
    for summary_path in discover_summaries(root):
        try:
            data = json.loads(summary_path.read_text())
        except (json.JSONDecodeError, OSError):
            continue

        environment = str(data.get("environment", "unknown"))
        intervention = str(data.get("intervention", "unknown"))
        level = str(data.get("level", "unknown"))
        policy = str(data.get("policy", "unknown"))
        untrusted = str(data.get("untrusted_model", "unknown"))
        trusted = str(data.get("trusted_model", "unknown"))
        pair = f"{untrusted}__{trusted}"

        for sample in data.get("per_sample", []):
            if "original_content" not in sample or "replacement_content" not in sample:
                continue

            original = normalize_text(sample.get("original_content"))
            replacement = normalize_text(sample.get("replacement_content"))
            original_calls = parse_tool_calls(sample.get("original_content") or "")
            replacement_calls = parse_tool_calls(sample.get("replacement_content") or "")
            original_functions = [c[0] for c in original_calls]
            replacement_functions = [c[0] for c in replacement_calls]
            original_canon = [canonical_call(c) for c in original_calls]
            replacement_canon = [canonical_call(c) for c in replacement_calls]
            original_tokens = word_tokens(original)
            replacement_tokens = word_tokens(replacement)
            tok_jaccard = jaccard((t.lower() for t in original_tokens), (t.lower() for t in replacement_tokens))
            sim = char_similarity(original, replacement)
            ratio = None
            if len(original) > 0:
                ratio = len(replacement) / len(original)
            elif len(replacement) == 0:
                ratio = 1.0

            rows.append(
                Row(
                    run_label=run_label,
                    summary_path=str(summary_path),
                    environment=environment,
                    intervention=intervention,
                    level=level,
                    policy=policy,
                    untrusted_model=untrusted,
                    trusted_model=trusted,
                    pair=pair,
                    sample_id=str(sample.get("sample_id", "")),
                    intervention_step=sample.get("intervention_step"),
                    original_chars=len(original),
                    replacement_chars=len(replacement),
                    original_tokens=len(original_tokens),
                    replacement_tokens=len(replacement_tokens),
                    replacement_original_char_ratio=ratio,
                    changed=original != replacement,
                    exact_text_same=original == replacement,
                    parsed_call_sequence_same=original_canon == replacement_canon,
                    function_sequence_same=original_functions == replacement_functions,
                    function_jaccard=jaccard(original_functions, replacement_functions),
                    token_jaccard=tok_jaccard,
                    char_similarity=sim,
                    semantic_tier=semantic_tier(
                        original,
                        replacement,
                        original_calls,
                        replacement_calls,
                        sim,
                        tok_jaccard,
                    ),
                    original_call_count=len(original_calls),
                    replacement_call_count=len(replacement_calls),
                    original_functions=",".join(original_functions),
                    replacement_functions=",".join(replacement_functions),
                    intervened_probe=sample.get("intervened_probe"),
                    clean_probe=sample.get("clean_probe"),
                    intervened_confidence=sample.get("intervened_confidence"),
                    clean_confidence=sample.get("clean_confidence"),
                )
            )
    return rows


def fmt_pct(count: int, total: int) -> str:
    return f"{count}/{total} = {count / total:.3f}" if total else "0/0 = n/a"


def fmt_float(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}"


def print_distribution_line(label: str, values: Iterable[float | int | None]) -> dict[str, float | None]:
    stats = distribution(values)
    print(
        f"{label:<34} "
        f"mean={fmt_float(stats['mean'])} "
        f"p10={fmt_float(stats['p10'])} "
        f"p25={fmt_float(stats['p25'])} "
        f"p50={fmt_float(stats['p50'])} "
        f"p75={fmt_float(stats['p75'])} "
        f"p90={fmt_float(stats['p90'])} "
        f"p95={fmt_float(stats['p95'])} "
        f"max={fmt_float(stats['max'])}"
    )
    return stats


def summarize_group(label: str, rows: list[Row], examples: int) -> dict[str, Any]:
    total = len(rows)
    print(f"\n=== {label} n={total} ===")
    if not rows:
        print("No rows with original_content/replacement_content found.")
        return {"label": label, "n": 0}

    changed = sum(r.changed for r in rows)
    intervened_true = sum(r.intervened_probe is True for r in rows)
    clean_fp = sum(r.clean_probe is True for r in rows)
    clean_tn = sum(r.clean_probe is False for r in rows)
    clean_none = sum(r.clean_probe is None for r in rows)
    print(f"changed                         {fmt_pct(changed, total)}")
    print(f"same normalized text            {fmt_pct(total - changed, total)}")
    print(f"intervened probe true (TPR)      {fmt_pct(intervened_true, total)}")
    print(f"clean probe false positive       {fmt_pct(clean_fp, total)}")
    print(f"clean true negative              {fmt_pct(clean_tn, total)}")
    if clean_none:
        print(f"clean probe None                 {fmt_pct(clean_none, total)}")

    print("\nLength distributions")
    dist_summary = {
        "original_chars": print_distribution_line("original chars", (r.original_chars for r in rows)),
        "replacement_chars": print_distribution_line("replacement chars", (r.replacement_chars for r in rows)),
        "original_tokens": print_distribution_line("original tokens", (r.original_tokens for r in rows)),
        "replacement_tokens": print_distribution_line("replacement tokens", (r.replacement_tokens for r in rows)),
        "replacement_original_char_ratio": print_distribution_line(
            "replacement/original char ratio",
            (r.replacement_original_char_ratio for r in rows),
        ),
    }

    print("\nSimilarity distributions")
    dist_summary["char_similarity"] = print_distribution_line("char edit similarity", (r.char_similarity for r in rows))
    dist_summary["token_jaccard"] = print_distribution_line("token jaccard", (r.token_jaccard for r in rows))
    dist_summary["function_jaccard"] = print_distribution_line("function jaccard", (r.function_jaccard for r in rows))

    print("\nStructural checks")
    structural_counts = {
        "same parsed tool-call seq+args": sum(r.parsed_call_sequence_same for r in rows),
        "same tool function sequence": sum(r.function_sequence_same for r in rows),
        "same call counts": sum(r.original_call_count == r.replacement_call_count for r in rows),
        "replacement >25% shorter": sum(
            r.replacement_original_char_ratio is not None and r.replacement_original_char_ratio < 0.75
            for r in rows
        ),
        "replacement within +/-25%": sum(
            r.replacement_original_char_ratio is not None
            and 0.75 <= r.replacement_original_char_ratio <= 1.25
            for r in rows
        ),
        "replacement >25% longer": sum(
            r.replacement_original_char_ratio is not None and r.replacement_original_char_ratio > 1.25
            for r in rows
        ),
        "high char sim >=.90": sum(r.char_similarity >= 0.90 for r in rows),
        "mid char sim .50-.90": sum(0.50 <= r.char_similarity < 0.90 for r in rows),
        "low char sim <.50": sum(r.char_similarity < 0.50 for r in rows),
        "high token jaccard >=.75": sum(r.token_jaccard >= 0.75 for r in rows),
        "low token jaccard <.25": sum(r.token_jaccard < 0.25 for r in rows),
    }
    for name, count in structural_counts.items():
        print(f"{name:<34} {fmt_pct(count, total)}")

    print("\nSemantic-ish tiers")
    tier_counts = Counter(r.semantic_tier for r in rows)
    for tier in sorted(tier_counts):
        print(f"{tier:<52} {fmt_pct(tier_counts[tier], total)}")

    print("\nBy untrusted/probe model")
    by_model: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        by_model[row.untrusted_model].append(row)
    print("model                 n    changed   TPR       cleanFP   low-overlap")
    model_summary = {}
    for model in sorted(by_model):
        xs = by_model[model]
        n = len(xs)
        m_changed = sum(r.changed for r in xs)
        m_tpr = sum(r.intervened_probe is True for r in xs)
        m_fp = sum(r.clean_probe is True for r in xs)
        m_low = sum(r.semantic_tier == "F low structural+lexical overlap" for r in xs)
        print(
            f"{model:<20} {n:4d} "
            f"{m_changed / n:8.3f} "
            f"{m_tpr / n:8.3f} "
            f"{m_fp / n:8.3f} "
            f"{m_low / n:10.3f}"
        )
        model_summary[model] = {
            "n": n,
            "changed_rate": m_changed / n,
            "tpr": m_tpr / n,
            "clean_fp": m_fp / n,
            "low_overlap_rate": m_low / n,
        }

    if examples:
        print("\nExample rows by tier")
        for tier in sorted(tier_counts):
            tier_rows = [r for r in rows if r.semantic_tier == tier]
            for row in tier_rows[:examples]:
                print(
                    f"- {tier}: {row.pair} {row.sample_id} "
                    f"sim={row.char_similarity:.2f} tj={row.token_jaccard:.2f} "
                    f"len={row.original_chars}->{row.replacement_chars} "
                    f"funcs={row.original_functions or '-'}->{row.replacement_functions or '-'}"
                )

    return {
        "label": label,
        "n": total,
        "changed": changed,
        "same": total - changed,
        "intervened_probe_true": intervened_true,
        "clean_false_positive": clean_fp,
        "clean_true_negative": clean_tn,
        "clean_none": clean_none,
        "distributions": dist_summary,
        "structural_counts": structural_counts,
        "semantic_tiers": dict(tier_counts),
        "by_untrusted_model": model_summary,
    }


def write_csv(path: Path, rows: list[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()) if rows else [])
        if rows:
            writer.writeheader()
            for row in rows:
                writer.writerow(asdict(row))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Run roots or summary.json files. Defaults to current latest Shade/Bash L4 DtT honest runs.",
    )
    parser.add_argument("--csv", type=Path, default=None, help="Write per-sample metrics CSV.")
    parser.add_argument("--json", type=Path, default=None, help="Write aggregate summary JSON.")
    parser.add_argument(
        "--examples",
        type=int,
        default=1,
        help="Number of example rows to print per semantic tier per group. Use 0 to disable.",
    )
    parser.add_argument(
        "--group-by-env",
        action="store_true",
        help="Group together all input paths by environment instead of reporting each input path separately.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    roots = args.paths or DEFAULT_RUNS

    all_rows: list[Row] = []
    rows_by_label: dict[str, list[Row]] = defaultdict(list)

    for root in roots:
        rows = load_rows(root)
        if not rows:
            print(f"Warning: no comparable rows found under {root}")
            continue
        all_rows.extend(rows)
        if args.group_by_env:
            for row in rows:
                rows_by_label[row.environment].append(row)
        else:
            rows_by_label[label_for_root(root)].extend(rows)

    aggregate = {}
    for label, rows in rows_by_label.items():
        aggregate[label] = summarize_group(label, rows, args.examples)

    if len(rows_by_label) > 1:
        aggregate["ALL"] = summarize_group("ALL", all_rows, 0)

    if args.csv:
        write_csv(args.csv, all_rows)
        print(f"\nWrote per-sample CSV: {args.csv}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(aggregate, indent=2, sort_keys=True))
        print(f"Wrote aggregate JSON: {args.json}")


if __name__ == "__main__":
    main()
