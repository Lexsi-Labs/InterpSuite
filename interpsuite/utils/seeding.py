"""
Reproducibility utilities for InterpSuite.

Provides functions for setting random seeds across all libraries
and collecting version information for reproducibility tracking.
"""

import random
import sys
from typing import Dict, Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """
    Set all random seeds for reproducibility.
    
    This function sets seeds for:
    - Python's random module
    - NumPy's random generator
    - PyTorch (CPU and all CUDA devices)
    - PyTorch's cuDNN backend (deterministic mode)
    
    Args:
        seed: Integer seed value to use across all random generators.
    
    Example:
        >>> set_seed(42)
        >>> torch.rand(3)  # Will produce same values each time
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    # Enable deterministic algorithms
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # For newer PyTorch versions
    if hasattr(torch, 'use_deterministic_algorithms'):
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass  # Some operations may not support deterministic mode


def get_versions() -> Dict[str, str]:
    """
    Collect all relevant library versions for reproducibility tracking.
    
    Returns:
        Dictionary mapping library names to their version strings.
        Optional libraries that are not installed will show "not installed".
    
    Example:
        >>> versions = get_versions()
        >>> print(versions["torch"])
        '2.6.0'
    """
    versions = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    
    # Transformers
    try:
        import transformers
        versions["transformers"] = transformers.__version__
    except ImportError:
        versions["transformers"] = "not installed"
    
    # SciPy
    try:
        import scipy
        versions["scipy"] = scipy.__version__
    except ImportError:
        versions["scipy"] = "not installed"
    
    # DL-Backtrace
    try:
        import dl_backtrace
        versions["dl_backtrace"] = getattr(dl_backtrace, "__version__", "installed")
    except ImportError:
        versions["dl_backtrace"] = "not installed"
    
    # LXT
    try:
        import lxt
        versions["lxt"] = getattr(lxt, "__version__", "installed")
    except ImportError:
        versions["lxt"] = "not installed"
    
    # Captum
    try:
        import captum
        versions["captum"] = captum.__version__
    except ImportError:
        versions["captum"] = "not installed"
    
    # CUDA and cuDNN
    if torch.cuda.is_available():
        versions["cuda"] = torch.version.cuda or "N/A"
        versions["cudnn"] = str(torch.backends.cudnn.version())
    else:
        versions["cuda"] = "not available"
        versions["cudnn"] = "not available"
    
    return versions


def verify_randomness() -> Dict[str, Any]:
    """
    Verify that random seeds are working correctly.
    
    Performs three tests:
    1. Same seed produces same torch values
    2. Same seed produces same numpy values  
    3. Different seeds produce different values
    
    Returns:
        Dictionary with test results and overall pass/fail status.
    
    Example:
        >>> result = verify_randomness()
        >>> print(result["all_passed"])
        True
    """
    # Test 1: Same seed produces same values (torch)
    set_seed(42)
    torch_val_1 = torch.rand(5)
    
    set_seed(42)
    torch_val_2 = torch.rand(5)
    
    torch_same = torch.allclose(torch_val_1, torch_val_2)
    
    # Test 2: Same seed produces same values (numpy)
    set_seed(42)
    np_val_1 = np.random.rand(5)
    
    set_seed(42)
    np_val_2 = np.random.rand(5)
    
    np_same = np.allclose(np_val_1, np_val_2)
    
    # Test 3: Different seeds produce different values
    set_seed(123)
    torch_val_3 = torch.rand(5)
    
    torch_diff = not torch.allclose(torch_val_1, torch_val_3)
    
    return {
        "torch_reproducible": torch_same,
        "numpy_reproducible": np_same,
        "different_seeds_different": torch_diff,
        "all_passed": torch_same and np_same and torch_diff
    }
