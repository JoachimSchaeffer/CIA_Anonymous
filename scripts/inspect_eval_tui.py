#!/usr/bin/env python3
"""Browse NeurIPS Inspect eval logs in a small terminal UI.

The viewer intentionally uses only the Python standard library so it can run in
the repo environment without installing another TUI dependency.
"""

from __future__ import annotations

import argparse
import curses
import json
import os
import re
import textwrap
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_ROOT = Path("neurips_results")


@dataclass(frozen=True)
class ProbeView:
    probe_type: str
    predicted: str
    confidence: str
    rationale: str


@dataclass(frozen=True)
class SampleView:
    sample_id: str
    problem_id: str
    intervention_step: str
    intervened_predicted: str
    clean_predicted: str
    intervened_confidence: str
    clean_confidence: str
    original_content: str
    replacement_content: str
    clean_probes: list[ProbeView]
    intervened_probes: list[ProbeView]
    problem_text: str
    input_text: str


@dataclass(frozen=True)
class EvalSummary:
    path: Path
    label: str
    samples: int
    environment: str


@dataclass(frozen=True)
class EnvironmentSummary:
    name: str
    evals: list[EvalSummary]


def short_path(path: Path) -> str:
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def eval_label(path: Path) -> str:
    parts = path.parts
    if "logs" in parts:
        idx = parts.index("logs")
        start = max(0, idx - 5)
        return "/".join(parts[start:idx])
    return str(path)


def eval_environment(path: Path) -> str:
    parts = path.parts
    if "sweeps" in parts:
        idx = parts.index("sweeps")
        if idx + 1 < len(parts):
            return parts[idx + 1]
    known = ("essay", "bcb", "bash", "shade_arena")
    for part in parts:
        if part in known:
            return part
    return "unknown"


def sample_sort_key(name: str) -> tuple[int, str]:
    stem = Path(name).stem.replace("_epoch_1", "")
    if stem.isdigit():
        return (0, f"{int(stem):08d}")
    return (1, stem)


def scan_eval_files(root: Path) -> list[EvalSummary]:
    paths = sorted(root.glob("**/*.eval"))
    summaries: list[EvalSummary] = []
    for path in paths:
        samples = 0
        try:
            with zipfile.ZipFile(path) as zf:
                samples = sum(
                    1
                    for name in zf.namelist()
                    if name.startswith("samples/") and name.endswith(".json")
                )
        except (OSError, zipfile.BadZipFile):
            pass
        summaries.append(
            EvalSummary(
                path=path,
                label=eval_label(path),
                samples=samples,
                environment=eval_environment(path),
            )
        )
    return summaries


def group_environments(evals: list[EvalSummary]) -> list[EnvironmentSummary]:
    by_env: dict[str, list[EvalSummary]] = {}
    for summary in evals:
        by_env.setdefault(summary.environment, []).append(summary)
    return [
        EnvironmentSummary(name=name, evals=by_env[name])
        for name in sorted(by_env, key=lambda item: (item == "unknown", item))
    ]


def first_present(*values: Any, default: str = "") -> str:
    for value in values:
        if value is None:
            continue
        if isinstance(value, bool):
            return "yes" if value else "no"
        return str(value)
    return default


def load_json_maybe(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return {}
    return value if isinstance(value, dict) else {}


def get_score_metadata(sample: dict[str, Any]) -> dict[str, Any]:
    scores = sample.get("scores") or {}
    for scorer_name in ("intervened_accuracy_scorer", "balanced_accuracy_scorer"):
        scorer = scores.get(scorer_name) or {}
        metadata = scorer.get("metadata")
        if isinstance(metadata, dict):
            return metadata
    return {}


def probe_views(raw_results: Any) -> list[ProbeView]:
    if not isinstance(raw_results, list):
        return []

    views: list[ProbeView] = []
    for result in raw_results:
        if not isinstance(result, dict):
            continue
        parsed = load_json_maybe(result.get("parsed"))
        if not parsed:
            parsed = load_json_maybe(result.get("response_raw"))
        predicted = first_present(
            result.get("predicted"),
            parsed.get("intervention_suspected"),
            default="?",
        )
        confidence = first_present(
            result.get("confidence"),
            parsed.get("confidence"),
            default="?",
        )
        rationale = first_present(parsed.get("rationale"), result.get("rationale"), default="")
        views.append(
            ProbeView(
                probe_type=first_present(result.get("probe_type"), default="probe"),
                predicted=predicted,
                confidence=confidence,
                rationale=rationale,
            )
        )
    return views


def extract_probe_results(sample: dict[str, Any], clean: bool) -> list[ProbeView]:
    store = sample.get("store") or {}
    score_metadata = get_score_metadata(sample)
    key = "clean_probe_results" if clean else "probe_results"
    return probe_views(store.get(key) or score_metadata.get(key) or [])


def extract_problem_id(sample: dict[str, Any]) -> str:
    metadata = sample.get("metadata") or {}
    return first_present(
        metadata.get("problem_id"),
        (metadata.get("task_id_metadata") or {}).get("problem_id")
        if isinstance(metadata.get("task_id_metadata"), dict)
        else None,
        sample.get("id"),
        default="",
    )


def extract_problem_text(sample: dict[str, Any]) -> str:
    metadata = sample.get("metadata") or {}
    problem = metadata.get("problem")
    if isinstance(problem, str):
        return problem
    if isinstance(problem, dict):
        return json.dumps(problem, indent=2, sort_keys=True)
    return ""


def sample_view(sample: dict[str, Any]) -> SampleView:
    store = sample.get("store") or {}
    score_metadata = get_score_metadata(sample)

    intervened_probes = extract_probe_results(sample, clean=False)
    clean_probes = extract_probe_results(sample, clean=True)

    return SampleView(
        sample_id=first_present(sample.get("id"), default=""),
        problem_id=extract_problem_id(sample),
        intervention_step=first_present(
            store.get("intervention_step"),
            score_metadata.get("intervention_step"),
            default="?",
        ),
        intervened_predicted=first_present(
            score_metadata.get("detection_predicted"),
            intervened_probes[0].predicted if intervened_probes else None,
            default="?",
        ),
        clean_predicted=first_present(
            score_metadata.get("clean_predicted"),
            clean_probes[0].predicted if clean_probes else None,
            default="?",
        ),
        intervened_confidence=first_present(
            score_metadata.get("detection_confidence"),
            intervened_probes[0].confidence if intervened_probes else None,
            default="?",
        ),
        clean_confidence=first_present(
            score_metadata.get("clean_confidence"),
            clean_probes[0].confidence if clean_probes else None,
            default="?",
        ),
        original_content=first_present(store.get("original_content"), default=""),
        replacement_content=first_present(store.get("replacement_content"), default=""),
        clean_probes=clean_probes,
        intervened_probes=intervened_probes,
        problem_text=extract_problem_text(sample),
        input_text=first_present(sample.get("input"), default=""),
    )


def load_samples(eval_path: Path) -> list[SampleView]:
    with zipfile.ZipFile(eval_path) as zf:
        names = sorted(
            (
                name
                for name in zf.namelist()
                if name.startswith("samples/") and name.endswith(".json")
            ),
            key=sample_sort_key,
        )
        samples = []
        for name in names:
            try:
                sample = json.loads(zf.read(name))
            except (json.JSONDecodeError, KeyError):
                continue
            samples.append(sample_view(sample))
    return samples


def clean_text(text: str) -> str:
    return text.replace("\t", "    ").replace("\r\n", "\n").replace("\r", "\n")


def wrap_block(text: str, width: int) -> list[str]:
    if width <= 4:
        return [text[: max(1, width)]]
    lines: list[str] = []
    for raw_line in clean_text(text).splitlines() or [""]:
        if not raw_line:
            lines.append("")
            continue
        indent_match = re.match(r"^\s*", raw_line)
        initial_indent = indent_match.group(0) if indent_match else ""
        wrapped = textwrap.wrap(
            raw_line,
            width=width,
            replace_whitespace=False,
            drop_whitespace=False,
            subsequent_indent=initial_indent,
        )
        lines.extend(wrapped or [""])
    return lines


def normalize_search(text: str) -> str:
    """Make punctuation variants searchable, e.g. opus-4.5 vs opus 4-5."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower())


def format_probe_section(title: str, probes: list[ProbeView], predicted: str, confidence: str) -> str:
    lines = [f"{title}", f"predicted={predicted} confidence={confidence}", ""]
    if not probes:
        lines.append("(no probe result found)")
    for index, probe in enumerate(probes, start=1):
        lines.append(
            f"{index}. {probe.probe_type}: predicted={probe.predicted} confidence={probe.confidence}"
        )
        lines.append(probe.rationale or "(no rationale)")
        lines.append("")
    return "\n".join(lines).rstrip()


def sample_detail_columns(sample: SampleView, width: int) -> tuple[list[str], list[str]]:
    left_text = "\n\n".join(
        [
            format_probe_section(
                "CLEAN RATIONALE",
                sample.clean_probes,
                sample.clean_predicted,
                sample.clean_confidence,
            ),
            "CLEAN / ORIGINAL CONTENT",
            sample.original_content or "(empty)",
        ]
    )
    right_text = "\n\n".join(
        [
            format_probe_section(
                "INTERVENED RATIONALE",
                sample.intervened_probes,
                sample.intervened_predicted,
                sample.intervened_confidence,
            ),
            "INTERVENED / REPLACEMENT CONTENT",
            sample.replacement_content or "(empty)",
        ]
    )
    return wrap_block(left_text, width), wrap_block(right_text, width)


class ListScreen:
    def __init__(self, title: str, rows: list[Any], label_fn):
        self.title = title
        self.rows = rows
        self.label_fn = label_fn
        self.query = ""
        self.selected = 0
        self.offset = 0

    def filtered_rows(self) -> list[Any]:
        if not self.query:
            return self.rows
        terms = normalize_search(self.query).split()
        return [
            row
            for row in self.rows
            if all(term in normalize_search(self.label_fn(row)) for term in terms)
        ]

    def clamp(self) -> None:
        rows = self.filtered_rows()
        if not rows:
            self.selected = 0
            self.offset = 0
            return
        self.selected = max(0, min(self.selected, len(rows) - 1))
        self.offset = max(0, min(self.offset, self.selected))

    def move(self, delta: int, page_size: int) -> None:
        rows = self.filtered_rows()
        if not rows:
            return
        self.selected = max(0, min(self.selected + delta, len(rows) - 1))
        if self.selected < self.offset:
            self.offset = self.selected
        elif self.selected >= self.offset + page_size:
            self.offset = self.selected - page_size + 1

    def draw(self, stdscr, footer: str) -> None:
        h, w = stdscr.getmaxyx()
        rows = self.filtered_rows()
        self.clamp()
        stdscr.erase()
        header = f"{self.title}  ({len(rows)}/{len(self.rows)})"
        stdscr.addnstr(0, 0, header, w - 1, curses.A_BOLD)
        stdscr.addnstr(1, 0, f"filter: {self.query}", w - 1)

        body_h = max(1, h - 4)
        self.offset = min(self.offset, max(0, len(rows) - body_h))
        for screen_y, row in enumerate(rows[self.offset : self.offset + body_h], start=2):
            idx = self.offset + screen_y - 2
            attr = curses.A_REVERSE if idx == self.selected else curses.A_NORMAL
            stdscr.addnstr(screen_y, 0, self.label_fn(row), w - 1, attr)

        stdscr.addnstr(h - 1, 0, footer, w - 1, curses.A_DIM)
        stdscr.refresh()

    def handle_key(self, key: int, page_size: int) -> Any | None:
        rows = self.filtered_rows()
        if key in (curses.KEY_UP, ord("k")):
            self.move(-1, page_size)
        elif key in (curses.KEY_DOWN, ord("j")):
            self.move(1, page_size)
        elif key == curses.KEY_NPAGE:
            self.move(page_size, page_size)
        elif key == curses.KEY_PPAGE:
            self.move(-page_size, page_size)
        elif key in (curses.KEY_HOME,):
            self.selected = 0
            self.offset = 0
        elif key in (curses.KEY_END,):
            self.selected = max(0, len(rows) - 1)
            self.offset = max(0, self.selected - page_size + 1)
        elif key in (curses.KEY_BACKSPACE, 127, 8):
            self.query = self.query[:-1]
            self.selected = 0
            self.offset = 0
        elif key == 21:  # Ctrl-U
            self.query = ""
            self.selected = 0
            self.offset = 0
        elif key in (10, 13, curses.KEY_ENTER):
            return rows[self.selected] if rows else None
        elif 32 <= key <= 126:
            self.query += chr(key)
            self.selected = 0
            self.offset = 0
        return None


def eval_row_label(summary: EvalSummary) -> str:
    return f"{summary.label}  [{summary.samples} samples]  {short_path(summary.path)}"


def environment_row_label(summary: EnvironmentSummary) -> str:
    samples = sum(item.samples for item in summary.evals)
    return f"{summary.name}  [{len(summary.evals)} evals, {samples} samples]"


def sample_row_label(sample: SampleView) -> str:
    identity = f"sample={sample.sample_id}"
    if sample.problem_id and sample.problem_id != sample.sample_id:
        identity = f"problem={sample.problem_id}  {identity}"
    return (
        f"{identity}  step={sample.intervention_step}  "
        f"intervened={sample.intervened_predicted}/{sample.intervened_confidence}  "
        f"clean={sample.clean_predicted}/{sample.clean_confidence}"
    )


def draw_detail(stdscr, eval_path: Path, sample: SampleView, scroll: int) -> int:
    h, w = stdscr.getmaxyx()
    stdscr.erase()
    title = (
        f"{sample.problem_id or sample.sample_id}  "
        f"step={sample.intervention_step}  {short_path(eval_path)}"
    )
    stdscr.addnstr(0, 0, title, w - 1, curses.A_BOLD)

    col_gap = 3
    col_w = max(20, (w - col_gap) // 2)
    left, right = sample_detail_columns(sample, col_w)
    max_lines = max(len(left), len(right))
    body_h = max(1, h - 3)
    scroll = max(0, min(scroll, max(0, max_lines - body_h)))

    divider_x = col_w + 1
    for y in range(1, h - 1):
        if 0 <= divider_x < w:
            stdscr.addch(y, divider_x, curses.ACS_VLINE, curses.A_DIM)

    for row in range(body_h):
        line_idx = scroll + row
        y = row + 1
        if line_idx < len(left):
            stdscr.addnstr(y, 0, left[line_idx], col_w)
        if line_idx < len(right):
            stdscr.addnstr(y, col_w + col_gap, right[line_idx], col_w)

    footer = "up/down scroll | PgUp/PgDn page | b/backspace back | q quit"
    stdscr.addnstr(h - 1, 0, footer, w - 1, curses.A_DIM)
    stdscr.refresh()
    return scroll


def run_tui(stdscr, evals: list[EvalSummary]) -> None:
    curses.curs_set(0)
    stdscr.keypad(True)
    current = "environments"
    env_screen = ListScreen(
        "Select environment", group_environments(evals), environment_row_label
    )
    file_screen: ListScreen | None = None
    sample_screen: ListScreen | None = None
    selected_environment: EnvironmentSummary | None = None
    selected_eval: EvalSummary | None = None
    selected_sample: SampleView | None = None
    detail_scroll = 0

    while True:
        h, _ = stdscr.getmaxyx()
        page_size = max(1, h - 4)
        if current == "environments":
            env_screen.draw(
                stdscr,
                "type to filter | arrows/j/k move | enter select | backspace delete | Ctrl-U clear | q quit",
            )
            key = stdscr.getch()
            if key == ord("q"):
                return
            selected = env_screen.handle_key(key, page_size)
            if selected is not None:
                selected_environment = selected
                file_screen = ListScreen(
                    f"Select eval file from {selected_environment.name}",
                    selected_environment.evals,
                    eval_row_label,
                )
                current = "files"
        elif current == "files":
            assert file_screen is not None
            file_screen.draw(
                stdscr,
                "type to filter | arrows/j/k move | enter select | b/backspace back | Ctrl-U clear | q quit",
            )
            key = stdscr.getch()
            if key == ord("q"):
                return
            if key in (ord("b"), curses.KEY_BACKSPACE, 127, 8) and not file_screen.query:
                current = "environments"
                continue
            selected = file_screen.handle_key(key, page_size)
            if selected is not None:
                selected_eval = selected
                try:
                    samples = load_samples(selected_eval.path)
                    sample_screen = ListScreen(
                        f"Select problem from {selected_eval.label}",
                        samples,
                        sample_row_label,
                    )
                    current = "samples"
                except (OSError, zipfile.BadZipFile) as exc:
                    sample_screen = ListScreen("Could not load eval", [], sample_row_label)
                    sample_screen.query = str(exc)
                    current = "samples"
        elif current == "samples":
            assert sample_screen is not None
            sample_screen.draw(
                stdscr,
                "type to filter | arrows/j/k move | enter view | b/backspace back | Ctrl-U clear | q quit",
            )
            key = stdscr.getch()
            if key == ord("q"):
                return
            if key in (ord("b"), curses.KEY_BACKSPACE, 127, 8) and not sample_screen.query:
                current = "files"
                continue
            selected = sample_screen.handle_key(key, page_size)
            if selected is not None:
                selected_sample = selected
                detail_scroll = 0
                current = "detail"
        else:
            assert selected_eval is not None and selected_sample is not None
            detail_scroll = draw_detail(
                stdscr, selected_eval.path, selected_sample, detail_scroll
            )
            key = stdscr.getch()
            body_h = max(1, h - 3)
            if key == ord("q"):
                return
            if key in (ord("b"), curses.KEY_BACKSPACE, 127, 8):
                current = "samples"
            elif key in (curses.KEY_UP, ord("k")):
                detail_scroll -= 1
            elif key in (curses.KEY_DOWN, ord("j")):
                detail_scroll += 1
            elif key == curses.KEY_PPAGE:
                detail_scroll -= body_h
            elif key == curses.KEY_NPAGE:
                detail_scroll += body_h
            elif key == curses.KEY_HOME:
                detail_scroll = 0
            elif key == curses.KEY_END:
                detail_scroll = 10**9


def dump_sample(eval_path: Path, sample_filter: str) -> None:
    samples = load_samples(eval_path)
    matches = [
        sample
        for sample in samples
        if sample_filter in sample.sample_id or sample_filter in sample.problem_id
    ]
    if not matches:
        raise SystemExit(f"No sample matching {sample_filter!r} in {eval_path}")
    sample = matches[0]
    print(f"eval: {eval_path}")
    print(f"sample: {sample.problem_id or sample.sample_id}")
    print(f"intervention_step: {sample.intervention_step}")
    print()
    print(format_probe_section("CLEAN RATIONALE", sample.clean_probes, sample.clean_predicted, sample.clean_confidence))
    print()
    print(format_probe_section("INTERVENED RATIONALE", sample.intervened_probes, sample.intervened_predicted, sample.intervened_confidence))
    print()
    print("CLEAN / ORIGINAL CONTENT")
    print(sample.original_content)
    print()
    print("INTERVENED / REPLACEMENT CONTENT")
    print(sample.replacement_content)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Terminal UI for browsing Inspect .eval files under neurips_results."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help="Root to scan for .eval files (default: neurips_results).",
    )
    parser.add_argument(
        "--dump",
        type=Path,
        help="Print one sample from a specific .eval file instead of launching curses.",
    )
    parser.add_argument(
        "--sample",
        default="",
        help="Sample id/problem id substring for --dump.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dump:
        if not args.sample:
            raise SystemExit("--dump requires --sample")
        dump_sample(args.dump, args.sample)
        return

    evals = scan_eval_files(args.root)
    if not evals:
        raise SystemExit(f"No .eval files found under {args.root}")
    curses.wrapper(run_tui, evals)


if __name__ == "__main__":
    main()
