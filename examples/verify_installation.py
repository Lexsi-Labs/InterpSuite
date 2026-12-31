#!/usr/bin/env python3
"""
Installation verification script for InterpSuite.
Checks that all required components are properly installed and up-to-date.
"""

def verify_installation():
    """Verify that InterpSuite is properly installed with all features."""
    print("="*60)
    print("INTERPSUITE INSTALLATION VERIFICATION")
    print("="*60)
    
    issues = []
    
    # Check core imports
    try:
        import torch
        import numpy as np
        import scipy
        print("Core dependencies (torch, numpy, scipy)")
    except ImportError as e:
        issues.append(f"Missing core dependency: {e}")
        print(f"Core dependencies: {e}")
    
    # Check InterpSuite imports
    try:
        from interpsuite.core.run import ExplanationRun
        from interpsuite.core.methods.relevance import LRPMethod
        from interpsuite.core.methods.gradient import IntegratedGradients
        from interpsuite.core.target import LogitTarget
        print("InterpSuite core modules")
    except ImportError as e:
        issues.append(f"InterpSuite core import error: {e}")
        print(f"InterpSuite core: {e}")
    
    # Check evaluation modules
    try:
        from interpsuite.evaluation.run_metrics import run_evaluation
        from interpsuite.evaluation.faithfulness import FaithfulnessMetrics
        from interpsuite.evaluation.sanity import SanityMetrics
        from interpsuite.evaluation.stability import StabilityMetrics
        print("Evaluation modules")
    except ImportError as e:
        issues.append(f"Evaluation module import error: {e}")
        print(f"Evaluation modules: {e}")
        return False
    
    # Check LOO correlation specifically
    if hasattr(FaithfulnessMetrics, 'loo_correlation'):
        print("LOO correlation method available")
    else:
        issues.append("LOO correlation method not found in FaithfulnessMetrics")
        print("LOO correlation method missing")
    
    # Check method availability
    methods_to_check = ['deletion_curve', 'insertion_curve']
    for method_name in methods_to_check:
        if hasattr(FaithfulnessMetrics, method_name):
            print(f"{method_name} method available")
        else:
            issues.append(f"{method_name} method not found")
            print(f"{method_name} method missing")
    
    # Check LXT availability (for LRP)
    try:
        import lxt
        print("LXT library available (for LRP)")
    except ImportError:
        print(" LXT library not available (LRP will use fallback)")
    
    # Check transformers
    try:
        import transformers
        print(f"Transformers library (version: {transformers.__version__})")
    except ImportError as e:
        issues.append(f"Transformers library missing: {e}")
        print(f"Transformers library: {e}")

    # DLBacktrace is installed with the library but runs only on an NVIDIA GPU machine with the CUDA toolkit.
    # It is reported, not counted as an issue: every other method works without it.
    try:
        import interpsuite
        status = interpsuite.dlbacktrace_status()
        if status["available"]:
            print("DLBacktrace (GPU only): can run on this machine")
        else:
            print(f" DLBacktrace (GPU only): cannot run on this machine. {status['reason']}")
    except Exception as e:
        print(f" DLBacktrace status could not be read: {e}")

    print("\n" + "="*60)
    if not issues:
        print("INSTALLATION VERIFIED!")
        print("The components checked above are installed. See the DLBacktrace line for whether it can run here.")
        print("You can proceed with running InterpSuite evaluations.")
    else:
        print("INSTALLATION ISSUES FOUND:")
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")
        print("\nTo fix these issues:")
        print("  1. Ensure you have the latest version of the repository")
        print("  2. Run: pip install -e . (in the repository root)")
        print("  3. Restart your Python kernel/runtime")
    print("="*60)
    
    return len(issues) == 0

if __name__ == "__main__":
    verify_installation()