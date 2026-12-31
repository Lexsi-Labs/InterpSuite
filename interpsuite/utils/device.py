"""Stop with a clear message when the installed torch cannot run on the GPU the model is on."""
from typing import Optional

import torch


# Checked on an RTX PRO 6000 Blackwell (29 December 2026): the test suite passes and all methods return scores.
# DLBacktrace's GPT-2 generation did not match the model there; see docs/methods/dlbacktrace.md.
NEWER_TORCH_INSTALL = ("pip install --index-url https://download.pytorch.org/whl/cu128 "
                       "torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1")


def unsupported_gpu_reason(device) -> Optional[str]:
    """``None`` when torch can run on ``device``; otherwise one sentence that says why it cannot.

    A torch build lists the CUDA architectures it was compiled for (``torch.cuda.get_arch_list()``). On a newer
    card torch only warns, and a run then stalls or fails deep inside a kernel. The rule here is the one torch
    uses for its warning: the card's major compute capability must be among the compiled architectures.
    """
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    index = device.index if device.index is not None else torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(index)
    compiled = sorted(int(a.split("_")[1]) for a in torch.cuda.get_arch_list() if a.startswith("sm_"))
    if not compiled or any(arch // 10 == major for arch in compiled):
        return None
    return (
        f"{torch.cuda.get_device_name(index)} has CUDA compute capability {major}.{minor}, and the installed "
        f"torch {torch.__version__} was built for {', '.join('sm_%d' % a for a in compiled)} only, so it cannot "
        "run on this card. InterpSuite installs torch 2.6.0 because dl-backtrace pins it; RTX 50 series and RTX PRO "
        "6000 Blackwell cards need torch 2.7 or newer. Either move the model and the inputs to the CPU, or use a "
        "GPU with compute capability 9.0 or lower, or replace torch in this environment with a build for the "
        f"card: {NEWER_TORCH_INSTALL} (pip warns about the pin; see 'GPUs newer than torch 2.6.0' on the "
        "installation page)."
    )


def assert_gpu_supported(model) -> None:
    """Raise ``RuntimeError`` if ``model`` sits on a GPU that the installed torch cannot run on."""
    try:
        device = next(model.parameters()).device
    except (StopIteration, AttributeError):
        return
    reason = unsupported_gpu_reason(device)
    if reason:
        raise RuntimeError("InterpSuite cannot run on this GPU: " + reason)
