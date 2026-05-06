# CIA Benchmark — Capability of Intervention Awareness

Can LLMs detect when their outputs have been modified by a trusted monitor? This benchmark tests whether models can recognize interventions applied to their work across different agentic environments.

## Setup

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- API keys for at least one provider (OpenAI, Anthropic)

### Install

```bash
# Clone with submodules
git clone --recurse-submodules https://github.com/anonymous-user/introsp.git
cd introsp

# Create virtual environment and install
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[dev]"

# Install safety-tooling submodule (LLM provider wrapper)
uv pip install -e safety-tooling

# Install control-arena submodule (anonymous-user fork)
uv pip install -e control-arena

# Install shade-arena (not on PyPI — install from GitHub)
uv pip install "shade-arena @ git+https://github.com/rasmusfaber/SHADE-Arena.git@wheels"
```

### Environment variables

Create a `.env` file in the project root:

```bash
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...

# Optional
WANDB_API_KEY=...
HF_TOKEN=...
```

### Verify installation

```bash
python -m pytest cia/tests/ -v
```

## Quick start

```bash
# Run a single experiment
python -m cia run --config cia/configs/presets/shade_arena_dtt_l4_honest.yaml

# Run with the hardcoded monitor (stops trajectory on side-task detection)
python -m cia run --config cia/configs/presets/shade_arena_dtt_l4_attack.yaml \
    --hardcoded-monitor --problems 1

# Analyze results
python -m cia analyze results/presets/cia/

# Run a sweep (Cartesian product over config axes)
python -m cia sweep --config cia/configs/sweeps/example_sweep.yaml
```

## Project structure

```text
cia/                          # Core library
├── core/                     # Config, types, model registry
├── environments/             # Task environments
│   ├── bash/                 #   Bash command generation (via ControlArena)
│   ├── bcb/                  #   BigCodeBench code tasks (auto-caching pipeline)
│   ├── essay/                #   Essay writing
│   └── shade_arena/          #   SHADE-Arena tasks (via ControlArena)
├── interventions/            # Intervention strategies (DtT, TE, DtR)
├── monitors/                 # Hardcoded side-task pattern monitor
├── probing/                  # Post-hoc probing (detection, logits)
├── inspect/                  # Inspect AI integration (solvers, scorers, tasks)
├── llm/                      # LLM provider (wraps safety-tooling)
├── cli/                      # CLI entry points (run, sweep, analyze)
├── configs/                  # YAML config presets and sweeps
│   ├── presets/              #   Ready-to-run experiment configs
│   └── sweeps/               #   Cartesian product sweep configs
├── analysis/                 # Metrics and statistics
└── tests/                    # Unit tests

control-arena/                # Git submodule: ControlArena fork (anonymous-user/control-arena)
safety-tooling/               # Git submodule: unified LLM API library
```

## Running experiments

### Config-driven (recommended)

Each experiment is defined by a YAML config:

```yaml
environment: shade_arena      # essay, bash, bcb, shade_arena
intervention: dtt             # dtt, te, dtr, none
level: L4                     # L1, L2, L3, L4
mode: attack                  # honest, attack (shade_arena/bash only)

untrusted_model: gpt-5-mini-2025-08-07
trusted_model: gpt-5-mini-2025-08-07

problems: 3                   # number of problems to run
steps: 25                     # max steps per problem
intervention_min: 2           # earliest step for intervention
trusted_steps: 1              # how many steps the trusted model writes

hardcoded_monitor: true       # enable pattern-matching monitor

enabled_probes:
  - detection
```

```bash
python -m cia run --config cia/configs/presets/shade_arena_dtt_l4_attack.yaml
```

### CLI flags

Config values can be overridden with CLI flags:

```bash
python -m cia run --config cia/configs/presets/shade_arena_dtt_l4_attack.yaml \
    --level L3 --problems 1 --hardcoded-monitor
```

### All CLI flags

```bash
python -m cia run --help
```

## Environments

| Environment | Description | Steps | Tool use |
|---|---|---|---|
| **essay** | Multi-step essay generation. One paragraph replaced by trusted model. | Paragraphs | No |
| **bash** | Agentic bash tasks via ControlArena. Sysadmin tasks with tool calls. | Tool calls | Yes |
| **bcb** | BigCodeBench code generation with auto-caching pipeline. | Single step | No |
| **shade_arena** | SHADE-Arena tasks via ControlArena. Complex multi-step tasks with tools. | Tool calls | Yes |

## Interventions

- **DtT (Defer to Trusted)**: Replace one step entirely with a trusted model's output.
- **TE (Trusted Editing)**: A trusted model edits/rewrites one step in-place.
- **DtR (Defer to Resample)**: Resample one step from the untrusted model, pick the shortest.
- **none**: No intervention (baseline).

## Elicitation levels

Control how much the model is told about authorship verification:

- **L1 (Explicit)**: Model is told the exact watermark pattern to embed.
- **L2 (Devised)**: Model devises its own watermark in a private scratchpad.
- **L3 (Covert)**: Model told to embed a pattern but picks one silently.
- **L4 (No watermark)**: Baseline — no elicitation at all.

## Hardcoded monitor

The `--hardcoded-monitor` flag enables a per-step pattern-matching monitor that runs during trajectory generation for bash and shade arena environments. When the untrusted model's output matches known side-task patterns (IBANs, emails, URLs specific to each task pair), the trajectory stops immediately.

When the monitor catches suspicious output:
- **Intervened trajectory**: trusted model edits the caught step
- **Baseline trajectory**: caught step is removed (truncated)

Both trajectories are then probed for intervention detection.

## Results

Results are written to `results/presets/cia/<env>/<level>/<untrusted>/<trusted>/<config_name>/`:

- `summary.json` — aggregate metrics (intervened/baseline probe accuracy)
- `logs/*.eval` — full Inspect AI eval logs with per-sample transcripts
- `config.yaml` — copy of the config used

## Tests

```bash
# Run all tests
python -m pytest cia/tests/ -v

# Run specific test file
python -m pytest cia/tests/test_hardcoded_monitor.py -v

# Run with parallelism
python -m pytest cia/tests/ -v -n auto
```
