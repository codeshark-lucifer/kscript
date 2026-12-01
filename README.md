# KScript: Khmer Handwritten Character Recognition

This project trains a CRNN (CNN + bidirectional LSTM) with CTC loss to recognize
Khmer characters. The notebook and interactive drawing app automatically use
CUDA when available and fall back to CPU.

## Project files

- `main.ipynb` - dataset loading, model training, evaluation, and image inference.
- `test_model.py` - Pygame app for drawing a character and getting a live prediction.
- `cleanup_raw_image.py`, `filterdata.py`, `review_dataset.py` - dataset preparation
  and review utilities.
- `datasets.zip` - prepared dataset archive.
- `latest_drawn_characters_images.zip` - source image archive.
- `checkpoints/khmer_crnn_best.pt` - trained model used by the drawing app.

Extracted datasets and review state are intentionally excluded from Git. The
archives and checkpoint above are included in this repository.

## Requirements and setup

The project uses Python 3.15 (see `.python-version`) and `uv`.

```powershell
uv sync
```

The PyTorch CUDA 13.2 wheel is configured in `pyproject.toml`. It can run on CPU
when CUDA is unavailable; a compatible NVIDIA driver is needed to use the GPU.
Check the selected device with:

```powershell
uv run python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

## Run the drawing app

Run from the repository root so the relative checkpoint path resolves:

```powershell
uv run python test_model.py
```

Draw with the left mouse button. The prediction refreshes after the brush pauses
and when the mouse button is released. Press `C` or `Space` to clear, `[` or `]`
to change brush size, and `Esc` to quit.

## Train or evaluate the model

1. Extract the prepared dataset into the repository root:

   ```powershell
   Expand-Archive .\datasets.zip -DestinationPath .
   ```

   This creates `datasets\labels.csv` and `datasets\images\`.
2. Open `main.ipynb` in VS Code, select the project `.venv` kernel, and run the
   cells from top to bottom.

The notebook writes its best checkpoint to `checkpoints\khmer_crnn_best.pt`.
In Google Colab, it can mount Drive and use the dataset at `/content/datasets`.

## Dataset tools

Run the utility scripts from the repository root. `review_dataset.py` reads the
prepared `datasets\` directory. `cleanup_raw_image.py` and `filterdata.py`
process their configured source directories and write generated dataset files;
review their input/output settings before running them.

## GitHub and large assets

The repository includes both ZIP archives and the trained checkpoint. The
extracted dataset directories, virtual environment, notebook checkpoints, and
local review state are ignored by Git.
