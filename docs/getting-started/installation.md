# Installation

Requires **Python 3.10+** (CI tests 3.10, 3.11, and 3.12). A CUDA GPU is recommended for transformers and required for DLBacktrace; every other method runs on CPU.

## Install from GitHub

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cu126 \
    git+https://github.com/Lexsi-Labs/InterpSuite.git@main
```

The `--extra-index-url` flag selects the CUDA build of PyTorch (`torch==2.6.0`). Note that `dl-backtrace` pulls in TensorFlow.

## Install on a CPU-only machine

Install the CPU build of PyTorch first, then InterpSuite (every method except DLBacktrace works on CPU):

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install git+https://github.com/Lexsi-Labs/InterpSuite.git@main
```

## Install from source (editable)

```bash
git clone https://github.com/Lexsi-Labs/InterpSuite.git
cd InterpSuite
pip install --extra-index-url https://download.pytorch.org/whl/cu126 -e .
```

## Optional extras

`torchvision` and `matplotlib` are core dependencies, so vision models (VGG, ResNet, ViT) and plotting need no extras. Available extras from `pyproject.toml`:

```bash
pip install -e ".[dev]"       # pytest, black, isort, mypy
pip install -e ".[gpu]"       # GPUtil for VRAM stats
pip install -e ".[bert-lrp]"  # pins transformers>=4.52.3,<4.54 for full BERT LRP
pip install -e ".[all]"       # dev + gpu
```

Without a local clone, reference the extra directly (InterpSuite is not on PyPI):

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cu126 \
    "interpsuite[dev] @ git+https://github.com/Lexsi-Labs/InterpSuite.git@main"
```

## Models released in 2026 (`transformers` 5)

Models such as Qwen3.5, LFM2.5, and Gemma 4 require `transformers>=5`, which conflicts with `dl-backtrace==0.1.13`'s `transformers==4.52.3` pin. Use a separate environment, install `torch` and `transformers>=5` first, then install InterpSuite with `--no-deps`:

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cu126 \
    torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
    "transformers>=5" "numpy>=1.26.0,<2.6" scipy psutil pyyaml matplotlib \
    "zennit>=0.5.0" setuptools sentencepiece protobuf \
    "accelerate>=0.26.0" "datasets>=3.0"

pip install --no-deps git+https://github.com/Lexsi-Labs/InterpSuite.git@main
```

Set `USE_HUB_KERNELS=NO` when loading Qwen3.5 so `transformers` 5 does not download compiled kernels from the Hub. Neither `lxt` 2.1 nor `dl-backtrace` 0.1.13 can be imported with `transformers` 5, so LRP on transformers and DLBacktrace are unavailable in that environment; see [Supported Models](../supported-models.md).

## Version pins & hardware notes

!!! note "Why the version pins matter"
    `pyproject.toml` pins `torch==2.6.0`, `lxt==2.1.0`, and `dl-backtrace==0.1.13`, and allows `transformers>=4.52.3`. On a standard install, `dl-backtrace==0.1.13` resolves `transformers==4.52.3` automatically so LXT's transformer patching and DLBacktrace's FX graph tracing match the upstream APIs they expect.

!!! warning "BERT LRP needs transformers 4.53 or older"
    LXT 2.1's BERT rules were written for `transformers<=4.53`. With `4.54+`, BERT LRP uses only the LayerNorm rule (`backend="lxt_partial"` with a `RuntimeWarning`). Use the `bert-lrp` extra to pin `transformers>=4.52.3,<4.54`. See [LRP](../methods/lrp.md).

!!! warning "GPUs newer than torch 2.6.0 (Blackwell / RTX 50 series)"
    Pinned `torch==2.6.0` supports CUDA compute capabilities up to 9.0. On RTX 50 series or RTX PRO 6000 Blackwell cards, InterpSuite stops immediately with a `RuntimeError` naming the card ([troubleshooting](../user-guide/troubleshooting.md#gpu)). Use a supported GPU, CPU, or override PyTorch after installing:

    ```bash
    pip install --index-url https://download.pytorch.org/whl/cu128 \
        torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1
    ```

    `pip` warns about the `torch==2.6.0` pin, but installation completes. Checked on an RTX PRO 6000 Blackwell (29 Dec 2026, `torch==2.7.1+cu128`, `dl-backtrace==0.1.13`, `transformers==4.52.3`, Python 3.12, CUDA 13.2): 364 passed, 1 skipped, and all eight methods ran on GPT-2 and DistilBERT. Because this sits outside the pinned stack, note it when reporting results.

## Core Dependencies

| Package | Pin | Role |
|---|---|---|
| `torch` | `==2.6.0` | Tensor and autograd engine |
| `torchvision` | `==0.21.0` | Image models (VGG, ResNet, ViT) and LXT ViT rules |
| `transformers` | `>=4.52.3` | Models and tokenizers (`==4.52.3` resolved via `dl-backtrace`) |
| `lxt` | `==2.1.0` | AttnLRP rules for transformers |
| `dl-backtrace` | `==0.1.13` | FX graph-based relevance propagation |
| `zennit` | `>=0.5.0` | LRP composites for CNNs |
| `scipy`, `psutil` | `>=1.10.0`, `>=5.9.0` | Evaluation correlations and memory tracking |
| `datasets`, `accelerate`, `numpy`, `pyyaml`, `matplotlib` | `datasets>=3.0`, `numpy<2.6` | Calibration data, device placement, config, plots |

## Verify Installation

```python
import interpsuite, torch
print(interpsuite.__version__)   # 1.0.0
print("CUDA:", torch.cuda.is_available())
print("DLBacktrace:", interpsuite.dlbacktrace_status())
```

Minimal end-to-end check (no model downloads):

```python
from interpsuite import ExplanationRun, LogitTarget, Saliency
import torch, torch.nn as nn

model = nn.Sequential(
    nn.Conv2d(3, 8, 3), nn.ReLU(),
    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 2),
).eval()
inputs = {"pixel_values": torch.randn(1, 3, 16, 16)}

run = ExplanationRun(
    model=model, inputs=inputs,
    target_spec=LogitTarget(class_idx=0),
    method=Saliency(), task_type="image-classification", seed=42,
)
print(run.execute()["canonical"].values.shape)
```

From a clone, run `python examples/verify_installation.py` for a full environment and backend check.

## Next Steps

- [Quick Start](quickstart.md): run your first attribution end-to-end
- [Basic Concepts](basic-concepts.md): the run contract, raw vs. canonical output, and targets
- [Configuration](configuration.md): method configs and target specifications
