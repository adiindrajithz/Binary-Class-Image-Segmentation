# AGENTS.md — Binary Image Segmentation

Agent-specific rules and implementation invariants for this repository.

For project overview, folder structure, module summaries, configuration constants, `uv` setup, CLI usage, dataset layout, and Ruff commands, see [README.md](README.md):
- Overview, structure & modules: [Project Structure](README.md#project-structure), [Modules](README.md#modules)
- Config constants & data layout: [`src/config.py`](README.md#srcconfigpy), [Data](README.md#data)
- Local `uv` & CLI commands: [Quick Start (Local)](README.md#quick-start-local), [CLI Reference](README.md#cli-reference)
- Linting & formatting commands: [Code Style](README.md#code-style)

---

## Agent Rules & Invariants

### Models & Interface (`src/models.py`)
- **Uniform return format**: every model's `forward()` must return `{"out": logits}` (1-channel mask logits `(B, 1, H, W)` from 3-channel RGB `(B, 3, H, W)`). Never change this interface.
- **Model classes** (see [README.md](README.md#srcmodelspy) for builders/backbones): `MobileNetV3UNet`, `FPN`, `SAM2SegmentationModel`, `FCNBinary`.

### Configuration (`src/config.py`)
- **Always edit `src/config.py`** to change paths or hyperparameters — never hardcode values in other files.
- **Top-level imports only**: never import from `src.config` inside `src/` functions; keep imports at module top level.
- Resolve all project/dataset paths relative to `Path(__file__).resolve().parent.parent` — never hardcode absolute paths.

### Checkpoint Loading (`cli.py`)
- All checkpoints are saved as full pickled model objects (`torch.save(model, path)`), not state-dicts.
- PyTorch ≥ 2.6 requires explicit allowlisting — **always load via `_load_checkpoint(ckpt_path, device)` in `cli.py`** and never call `torch.load()` directly elsewhere.

### Dependencies
- **Do not add `scipy`** as a project dependency (it is unused in `src/` and `cli.py`, only a leftover install cell in the notebook).
- Use `uv run` when executing project tools locally (see [Quick Start](README.md#quick-start-local)).

---

## Code Style Conventions

Run Ruff before every commit (prefer `uv run ruff check src cli.py --fix && uv run ruff format src cli.py`; see [Code Style](README.md#code-style)).

Configured in `pyproject.toml` (`E`, `W`, `F`, `I`, `UP`, `B`, `C4`, `SIM`, `TID`):
- Line length: **100 characters**, double quotes (`"`).
- Python target: **3.12** — use modern syntax (`X | None`, `dict[str, int]`).
- Import order: stdlib → third-party (`torch`, `numpy`, ...) → `src.*`.
- Use `{}` literals instead of `dict()`.
- Use `contextlib.suppress()` instead of bare `try/except/pass`.

---

## Adding a New Model

1. Add the model class and builder function to `src/models.py` keeping the `{"out": logits}` return format.
2. Add its checkpoint path constant to `src/config.py`.
3. Register the model in `MODEL_REGISTRY` at the top of `cli.py`.
4. Add the model class to `safe_classes` inside `_load_checkpoint()` in `cli.py`.
5. Run `uv run ruff check src cli.py --fix && uv run ruff format src cli.py`.
