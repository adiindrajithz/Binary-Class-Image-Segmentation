# Binary Image Segmentation

Binary segmentation of people from background using four deep learning architectures:
**MobileNetV3-UNet · FPN · SAM 2 · FCN (ResNet50)**

**Live Demo:** [binary-class-image-segmentation.vercel.app](https://binary-class-image-segmentation.vercel.app/)

---

## Project Structure

```
Binary Image Segmentation/
│
├── src/                          # Reusable Python modules
│   ├── __init__.py
│   ├── config.py                 # Centralised hyper parameters & paths
│   ├── dataset.py                # Dataset classes & DataLoader factories
│   ├── models.py                 # All model architectures
│   ├── trainer.py                # Training loops, early stopping, plots
│   ├── metrics.py                # IoU, precision/recall/dice, eval loops
│   └── visualise.py              # Inference plots, benchmark bar chart
│
├── grayscaleImages/              # IMAGE DATASET  (unchanged)
│   ├── images/                   # Input images  (*.jpg)
│   ├── masks/                    # Binary masks  (*.png, 0 = background, 255 = person)
│   └── human_pixel_report.csv
│
├── JPEGImages/                   # Original colour images  (unchanged)
├── SegmentationClass/            # Original colour masks   (unchanged)
├── Visualizations/               # Visualisation outputs   (unchanged)
│
├── checkpoints/                  # Saved model weights (auto created)
│   ├── MobileNetV3UNet.pth
│   ├── fpn_model.pth
│   ├── sam2_model.pth
│   └── fcn_model.pth
│
├── outputs/                      # Any extra outputs (auto created)
│
├── web/                          # Static web UI (HTML / CSS / JS)
│   ├── index.html
│   ├── style.css
│   └── app.js
│
├── web_server.py                 # HTTP API server for web UI & deployment
├── Dockerfile                    # CPU-only PyTorch Docker image (downloads checkpoints)
├── .dockerignore                 # Excludes datasets & LFS pointers from Docker build
├── vercel.json                   # Vercel output directory & /api/* rewrite config
├── imageSegmentation_refactored.ipynb  # ← USE THIS NOTEBOOK
├── imageSegmentation.ipynb             # Original notebook (kept for reference)
├── cli.py                              # Command-line interface (argparse)
├── pyproject.toml                      # Project metadata, uv & Ruff config
├── uv.lock                             # Locked dependencies for uv
├── requirements.txt
└── README.md
```

---

## Modules

### `src/config.py`
Single source of truth for every configurable value.

| Constant | Value | Description |
|---|---|---|
| `IMAGE_DIR` | `grayscaleImages/images` | Input image directory |
| `MASK_DIR` | `grayscaleImages/masks` | Binary mask directory |
| `IMG_SIZE` | `(256, 256)` | Resize target for all models |
| `BATCH_SIZE` | 16 | Training batch size |
| `VAL_BATCH` | 32 | Validation / testing batch size |
| `UNET_EPOCHS` | 150 | Max epochs for MobileNetV3-UNet |
| `FPN_EPOCHS` | 50 | Max epochs for FPN |
| `SAM2_EPOCHS` | 150 | Max epochs for SAM 2 |
| `FCN_EPOCHS` | 150 | Max epochs for FCN |
| `EARLY_STOP_PATIENCE` | 5 | Early stopping patience |
| `LEARNING_RATE` | 1e-4 | Adam learning rate |
| `POS_WEIGHT_MAX` | 5.0 | Upper bound for BCE pos_weight |
| `PRED_THRESHOLD` | 0.5 | Sigmoid threshold |

### `src/dataset.py`
- `build_dataframes()` – scans image/mask directories, returns train/val/test DataFrames (70/15/15 split)
- `BinarySegmentationDataset` – PIL→Tensor, ImageNet normalisation, threshold-based mask binarisation
- `build_dataloaders()` – wraps standard datasets in DataLoaders

### `src/models.py`
| Factory | Architecture | Backbone |
|---|---|---|
| `build_mobileunet()` | Custom UNet | MobileNetV3-Large |
| `build_fpn()` | FPN (SMP or native fallback) | ResNet34 |
| `build_sam2()` | Two-way attention + decoder | Custom hierarchical encoder |
| `build_fcn()` | FCN | ResNet50 |

All models return `{"out": logits}` for a uniform interface.

### `src/trainer.py`
- `compute_pos_weight()` – class-balanced BCE weight from training data
- `train_model()` – generic training loop with early stopping (UNet / FPN / SAM 2 / FCN)
- `plot_training_curves()` – loss & IoU plots from history dict

### `src/metrics.py`
- `compute_batch_iou()` – vectorised per-batch IoU (used in training)
- `compute_iou()` – per-sample scalar IoU (used in evaluation)
- `evaluate_model()` – full test-set loop for standard models
- `print_eval_report()` – formatted console output

### `src/visualise.py`
- `denormalize_image()` – reverse ImageNet normalisation
- `visualise_predictions()` – 3-column plot (input / GT / prediction)
- `plot_benchmark_comparison()` – bar chart + comparison table

---

## Quick Start (Colab)

1. **Upload** the entire project folder to your Google Drive.
2. Open `imageSegmentation_refactored.ipynb` in Google Colab.
3. Update `PROJECT_ROOT` in **Cell 1** to match your Drive path.
4. Run all cells from top to bottom.

> [!IMPORTANT]
> The notebook mounts Google Drive and adds the project root to `sys.path` so that `from src.xxx import ...` works correctly in Colab.

---

## Quick Start (Local)

> **Python:** Requires **Python 3.12+** (built and tested with **Python 3.12.10**).

### Using `uv` (Recommended)

```bash
# Create .venv and install all locked dependencies (including CUDA PyTorch)
uv sync

# Run CLI commands inside the uv environment
uv run cli.py list-models
uv run cli.py data-info
uv run cli.py train --model unet --epochs 50

# Or use the installed script entry point
uv run seg list-models

# Build wheel and sdist packages into dist/
uv build
```

### Using `pip`

```bash
# Install dependencies
pip install -r requirements.txt

# Run the notebook locally with Jupyter
jupyter notebook imageSegmentation_refactored.ipynb
```

> [!NOTE]
> When running locally, comment out the Google Drive mount cells (Cells 0–1). The `config.py` uses `Path(__file__).resolve().parent.parent` to auto-detect the project root.

---

## CLI Reference

All training, evaluation, and inference tasks can be run directly from the terminal via `cli.py` — no notebook required.

### Commands at a glance

| Command | Description |
|---|---|
| `list-models` | Print all available model keys |
| `data-info` | Show dataset split sizes and config |
| `train` | Train one model or all models sequentially |
| `evaluate` | Evaluate a saved checkpoint on the test set |
| `predict` | Visualise predictions on test samples |
| `benchmark` | Compare all saved checkpoints in one table |

### Training

```bash
# Train UNet with default epochs (from config.py)
python cli.py train --model unet

# Train with custom epochs, learning rate, and show curves after
python cli.py train --model unet --epochs 50 --lr 3e-4 --plot-curves

# Train all models sequentially using config defaults
python cli.py train --model all

# Train on CPU explicitly
python cli.py train --model fpn --device cpu
```

> [!TIP]
> `--model` accepts: `unet`, `fpn`, `sam2`, `fcn`, or `all`.

### Evaluation

```bash
# Evaluate using the default checkpoint path from config.py
python cli.py evaluate --model unet

# Evaluate a specific checkpoint file
python cli.py evaluate --model fpn --checkpoint checkpoints/fpn_model.pth

# Change the prediction threshold
python cli.py evaluate --model sam2 --threshold 0.4
```

### Inference / Visualisation

```bash
# Visualise 4 test samples (default)
python cli.py predict --model unet

# Visualise 6 samples from a specific checkpoint
python cli.py predict --model unet --checkpoint checkpoints/MobileNetV3UNet.pth --num-samples 6
```

### Benchmark (all models)

```bash
# Evaluate every model that has a saved checkpoint and print comparison table
python cli.py benchmark
```

### Dataset info

```bash
# Print train / val / test split counts
python cli.py data-info

# Override data directories
python cli.py data-info --image-dir path/to/images --mask-dir path/to/masks
```

### Common flags

| Flag | Default | Applies to | Description |
|---|---|---|---|
| `--device` | `auto` | train, evaluate, predict, benchmark | `auto` / `cpu` / `cuda` / `mps` |
| `--epochs` / `-e` | config value | train | Override number of epochs |
| `--lr` | `1e-4` | train | Learning rate |
| `--patience` | `5` | train | Early-stopping patience |
| `--batch-size` | config value | train | Training batch size |
| `--checkpoint` | config path | train, evaluate, predict | Custom checkpoint file path |
| `--plot-curves` | off | train | Show loss/IoU curves after training |
| `--threshold` | `0.5` | evaluate, predict, benchmark | Binary prediction cutoff |
| `--num-samples` | `4` | predict | Number of test samples to visualise |
| `--img-size H W` | `256 256` | all | Image resize dimensions |
| `--seed` | `42` | all | Random seed for data split |

### Get help for any command

```bash
python cli.py --help
python cli.py train --help
python cli.py evaluate --help
```

---

## Data

Original Dataset: https://www.kaggle.com/datasets/kooaslansefat/uav-segmentation-aeroscapes

> [!NOTE]
For the training, I have not directly used the original dataset. Instead, I have followed the below steps to create a new dataset.
>- Get 1000 images that have the high human pixels randomly from the original dataset along with their mask images.
>- Convert those images into grayscaled version and save them in the `grayscaleImages` folder.


| Folder | Contents |
|---|---|
| `grayscaleImages/images/` | Grayscale JPEG images |
| `grayscaleImages/masks/` | Binary PNG masks (0 = background, 255 = person) |

Images and masks are **not** moved; they stay in their original locations. `config.py` resolves absolute paths relative to the project root.

---

## Model Checkpoints

Trained weights are saved to `checkpoints/` automatically during training.

| File | Model |
|---|---|
| `MobileNetV3UNet.pth` | Full model object (`torch.save(model, ...)`) |
| `fpn_model.pth` | Full model object |
| `sam2_model.pth` | Full model object |
| `fcn_model.pth` | State dict (`torch.save(model.state_dict(), ...)`) |

---

## Preserved from Original Notebook

| Aspect | Details |
|---|---|
| Model architectures | Identical (same layers, channels, skip connections) |
| Hyper-parameters | lr=1e-4, patience=5, pos_weight_max=5.0, threshold=0.5 |
| Preprocessing | ImageNet normalisation, 256×256 resize, NEAREST mask interpolation |
| Data split | 70/15/15, random_state=42 |
| Loss function | BCEWithLogitsLoss with class-balanced pos_weight |
| Optimiser | Adam |

---

## Deployment

The web app is deployed with a split frontend/backend architecture:

- **Frontend (Vercel):** Serves the static UI from `web/` and proxies `/api/*` requests to the backend via `vercel.json`.
  - Live URL: [https://binary-class-image-segmentation.vercel.app/](https://binary-class-image-segmentation.vercel.app/)
- **Backend (Railway — Docker):** Runs `web_server.py` inside a CPU-only PyTorch container built from `Dockerfile`.
  - Model checkpoints (`MobileNetV3UNet.pth`, `fpn_model.pth`, `sam2_model.pth`, `fcn_model.pth`) are downloaded at build time from the GitHub Release (`v1.0`) to avoid Git LFS pointer issues.
  - Only the active (user-selected) model is kept in memory at a time to reduce RAM usage.
  - Endpoints: `GET /api/health`, `GET /api/models`, `POST /api/segment`.

### Run Web UI Locally

```bash
uv run python web_server.py --host 127.0.0.1 --port 8000 --device auto
```

Then open `http://127.0.0.1:8000` in your browser.

---

## Code Style

This project uses **[Ruff](https://docs.astral.sh/ruff/)** for linting and formatting (configured in `pyproject.toml`).

```bash
# Install ruff
pip install ruff

# Check for issues
ruff check src cli.py

# Auto-fix all fixable issues
ruff check src cli.py --fix

# Format code
ruff format src cli.py
```

> [!TIP]
> Run `ruff check src cli.py --fix && ruff format src cli.py` before every commit to keep the codebase clean.

---

## Requirements

```
torch>=2.1.0
torchvision>=0.16.0
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
Pillow>=10.0.0
segmentation-models-pytorch>=0.3.3  # optional (FPN fallback available)
```
