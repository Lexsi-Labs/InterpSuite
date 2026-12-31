#!/usr/bin/env python3
"""
InterpSuite CLI: run explanations from YAML config or command-line arguments.

Usage:
  interpsuite run --config config.yaml
  interpsuite run --config config.yaml --method lrp
  python -m interpsuite.scripts.cli run --config config.yaml
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Ensure package is importable when run as script
if __name__ == "__main__" and __package__ is None:
    _root = Path(__file__).resolve().parents[1]
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

import yaml
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from interpsuite.core.run import ExplanationRun
from interpsuite.core.target import LogitTarget, resolve_target_spec
from interpsuite.core.methods.base import MethodRegistry
from interpsuite.core.methods.gradient import Saliency, GradientXInput, IntegratedGradients
# LRPMethod and DLBacktraceMethod imported lazily when needed
from interpsuite.storage.artifact_manager import ArtifactManager, SaveOptions
from interpsuite.storage.manifest import RunManifest
from interpsuite.evaluation.run_metrics import run_evaluation

# Map YAML/CLI method names to MethodRegistry names
METHOD_ALIASES = {
    "saliency": "Saliency",
    "grad_input": "GradientXInput",
    "gradient_x_input": "GradientXInput",
    "lrp": "LRP",
    "integrated_gradients": "IntegratedGradients",
    "dlbacktrace": "DLBacktrace",
    "kernel_shap": "KernelSHAP",
    "kernelshap": "KernelSHAP",
    "shap": "KernelSHAP",
}


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def get_method(name: str, config: dict | None) -> "AttributionMethod":
    alias = name.lower().replace("-", "_")
    reg_name = METHOD_ALIASES.get(alias, name)
    return MethodRegistry.get_method(reg_name, config=config or {})


def run_from_config(config_path: str, method_filter: list[str] | None = None) -> dict:
    config = load_config(config_path)
    exp = config.get("experiment", {})
    model_cfg = config.get("model", {})
    task_cfg = config.get("task", {})
    data_cfg = config.get("data", {})
    methods_cfg = config.get("methods", {})
    storage_cfg = config.get("storage", {})
    evaluation_cfg = config.get("evaluation", {})
    seed = config.get("reproducibility", {}).get("seed", 42)

    model_name = model_cfg.get("name", "textattack/bert-base-uncased-SST-2")
    task_type = task_cfg.get("type", "text-classification")
    device = model_cfg.get("device", "cpu")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    # Load model and tokenizer (text-classification default)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    model.to(device)

    sentences = data_cfg.get("test_sentences", ["This movie is great."])
    max_length = data_cfg.get("max_length", 128)
    inputs = tokenizer(
        sentences[0],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits
    pred_class = logits.argmax(dim=-1).item()
    true_class = data_cfg.get("true_class")
    spec_key = task_cfg.get("target_spec")
    if spec_key:
        try:
            target_spec = resolve_target_spec(
                spec_key,
                task_type,
                true_class=true_class,
                pred_class=pred_class,
                foil_class=data_cfg.get("foil_class"),
            )
        except ValueError as exc:
            # A target that cannot be resolved (a misspelled name, a missing class) must stop the run: quietly
            # explaining the predicted class instead would be an implicit target.
            raise ValueError(f"task.target_spec={spec_key!r} could not be resolved: {exc}") from exc
    else:
        target_spec = LogitTarget(class_idx=pred_class)
        print(f"  No task.target_spec in the config: explaining the logit of the predicted class ({pred_class}).")

    enabled = methods_cfg.get("enabled", ["saliency"])
    if method_filter:
        enabled = [m for m in enabled if m.lower() in [f.lower() for f in method_filter]]

    output_dir = exp.get("output_dir", "./interpsuite_artifacts")
    results = {}
    for method_key in enabled:
        method_config = methods_cfg.get(method_key) or {}
        if not isinstance(method_config, dict):
            method_config = {}
        try:
            method = get_method(method_key, method_config)
        except ValueError as e:
            print(f"  Skip {method_key}: {e}")
            continue
        run_id = f"{exp.get('run_id_prefix', 'run')}-{method_key}"
        run = ExplanationRun(
            model=model,
            inputs=inputs,
            target_spec=target_spec,
            method=method,
            task_type=task_type,
            seed=seed,
        )
        result = run.execute()
        results[method_key] = result

        # Run sanity/faithfulness/stability metrics when evaluation config is enabled
        metrics = {}
        sanity_checks = (evaluation_cfg.get("sanity_checks") or {})
        stability_checks = (evaluation_cfg.get("stability") or {})
        
        if (any(sanity_checks.get(k) for k in ("numeric_validity", "sensitivity", "deletion_curve", "insertion_curve", "randomization")) or
            stability_checks.get("enabled", False)):
            
            evaluation_config = {
                "sanity_checks": sanity_checks,
                "faithfulness": evaluation_cfg.get("faithfulness") or {},
                "stability": stability_checks,
            }
            
            # For stability checks, we need to provide method_fn
            randomization_config = None
            if stability_checks.get("enabled", False):
                def method_fn(m, inp):
                    # Re-run the same method with different seed
                    temp_run = ExplanationRun(
                        model=m,
                        inputs=inp,
                        target_spec=target_spec,
                        method=method,
                        task_type=task_type,
                        seed=None,  # Will be set by stability check
                    )
                    temp_result = temp_run.execute()
                    return temp_result["canonical"]
                
                randomization_config = {
                    "method_fn": method_fn,
                    "model_name": model_name,
                }
            
            metrics = run_evaluation(
                result,
                model,
                inputs,
                task_type,
                evaluation_config,
                tokenizer=tokenizer,
                randomization_config=randomization_config,
            )
            result["metrics"] = metrics

        if storage_cfg.get("save_raw_outputs", True):
            storage = ArtifactManager(output_dir)
            manifest = RunManifest(
                run_id=run_id,
                task_type=task_type,
                model_name=model_name,
                seed=seed,
                target_spec={"type": type(target_spec).__name__,
                             **{k: v for k, v in vars(target_spec).items()
                                if isinstance(v, (int, float, str, bool, list, tuple, type(None)))}},
                method_config=method_config,
                metrics=result.get("metrics", {}),
            )
            save_opts = SaveOptions(
                attribution_only=storage_cfg.get("attribution_only", False),
                save_graph_relevance=storage_cfg.get("save_graph_relevance", False),
                chunk_layer_wise=storage_cfg.get("chunk_layer_wise", False),
            )
            storage.save_run(
                manifest,
                result["raw"],
                result["canonical"],
                resource_usage=result.get("resource_usage"),
                save_options=save_opts,
            )
            print(f"  Saved {method_key} -> {output_dir}/{run_id}")
    return results


def main():
    parser = argparse.ArgumentParser(description="InterpSuite: run explanations from config or CLI")
    sub = parser.add_subparsers(dest="command", help="Command")
    run_parser = sub.add_parser("run", help="Run explanation(s) from config")
    run_parser.add_argument("--config", "-c", required=True, help="Path to YAML config")
    run_parser.add_argument("--method", "-m", action="append", help="Run only this method (can repeat)")
    list_parser = sub.add_parser("list-methods", help="List registered methods")
    args = parser.parse_args()

    if args.command == "list-methods":
        from interpsuite.core.methods.base import MethodRegistry
        # Trigger lazy imports to ensure all methods are registered
        try:
            from interpsuite.core.methods.relevance import LRPMethod
        except ImportError:
            pass
        try:
            from interpsuite.core.methods.relevance import DLBacktraceMethod
        except ImportError:
            pass
        print("Registered methods:", list(MethodRegistry._methods.keys()))
        return 0

    if args.command == "run":
        if not os.path.isfile(args.config):
            print(f"Config not found: {args.config}")
            return 1
        run_from_config(args.config, method_filter=args.method)
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
