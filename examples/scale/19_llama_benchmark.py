#!/usr/bin/env python3
"""
InterpSuite Example 19: Llama 3.1-8B — Method Benchmark

Systematically compares IntegratedGradients, LRP, and DLBacktrace on the
same factual prompts over Llama-3.1-8B to show how to SELECT a method by:

  1. Layer-wise relevance distributions (top layers, per-kind mass)
  2. Depth profiles (early / mid / late attribution)
  3. Sparsity profiles (concentrated vs diffuse attribution)
  4. Pairwise method agreement (cosine similarity on fingerprints)
  5. Runtime and memory benchmark
  6. Method selection summary table

Run:
    python examples/scale/19_llama_benchmark.py
"""
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore", category=UserWarning)


import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from interpsuite import (
    ExplanationRun, MaxLogitTarget,
    IntegratedGradients, LRPMethod, DLBacktraceMethod,
    CalibrationRunner, DataAdapter,
)
from interpsuite.core.target import GenerationTarget
from interpsuite.sweep.summary import build_summary
from interpsuite.sweep.sweep import compare_summaries


MODEL_NAME = "meta-llama/Llama-3.1-8B"
N_DEPTH_BUCKETS = 3
IG_STEPS = 8

PROMPTS = [
    "The capital of France is",
    "The first president of the United States was",
    "Water boils at",
    "The speed of light is approximately",
    "Shakespeare wrote",
]


HF_TOKEN = None  # Replace with your token: HF_TOKEN = 'hf_...'
def load_model(device):
    dtype = torch.float16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        token=HF_TOKEN
    )
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype,
        token=HF_TOKEN
    )

    model.eval().to(device)
    return model, tokenizer


def _bar(val, max_val, width=30):
    import math
    if math.isnan(val) or math.isnan(max_val) or max_val <= 0:
        return "░" * width
    filled = min(width, int(round(val / max(max_val, 1e-9) * width)))
    return "█" * filled + "░" * (width - filled)


# ── IG calibration ────────────────────────────────────────────────────────────

def run_ig(model, tokenizer, device):
    """Run IntegratedGradients through CalibrationRunner, which aggregates
    layer-wise neuron relevance across the prompts."""
    t0 = time.time()
    runner = CalibrationRunner(
        method_name="IntegratedGradients",
        target_spec=MaxLogitTarget(),
        task_type="generation",
        reduce="mean",
        method_config={"n_steps": IG_STEPS, "return_layer_wise": True},
        signed=True,
    )
    batches = DataAdapter.batch_prepare(PROMPTS, tokenizer, batch_size=1,
                                        max_length=32, device=device)
    result = runner.run(model, batches, tokenizer=tokenizer, seed=42)
    elapsed = time.time() - t0
    return result, elapsed


# ── LRP per-prompt (manual aggregation) ───────────────────────────────────────

def run_lrp(model, tokenizer, device):
    """Run LRP with a manual aggregation loop.

    Note from an earlier run on Llama-3.1-8B: LRP captured all 290 layers but
    most of them had zero relevance. This has not been rechecked on 1.0.0.
    """
    t0 = time.time()
    accumulated = {}
    n_seen = 0
    layer_type_map_captured = {}
    
    lrp_method = LRPMethod(config={"return_layer_wise": True})

    for prompt in PROMPTS:
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=32)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        run = ExplanationRun(
            model=model,
            inputs=inputs,
            target_spec=MaxLogitTarget(),
            method=lrp_method,
            task_type="generation",
            tokenizer=tokenizer,
            seed=42,
        )
        result = run.execute()
        raw = result["raw"]
        scores = raw.get_neuron_scores()
        if not layer_type_map_captured:
            layer_type_map_captured = raw.metadata.get("layer_type_map", {})

        for layer, tensor in scores.items():
            t = tensor.detach().cpu().float()
            t = torch.nan_to_num(t, nan=0.0)
            if layer not in accumulated:
                accumulated[layer] = t.clone()
            else:
                accumulated[layer] += t
        n_seen += 1

    # Average
    for layer in accumulated:
        accumulated[layer] /= n_seen

    elapsed = time.time() - t0

    from interpsuite.calibration.runner import CalibrationResult
    cal_result = CalibrationResult(
        neuron_importance=accumulated,
        n_samples_seen=n_seen,
        method_name="LRP",
        reduce_mode="mean",
        per_layer_stats={},
        layer_type_map=layer_type_map_captured,
    )
    return cal_result, elapsed


# ── DLBacktrace single-token attribution ─────────────────────────────────────

def run_dlb(model, tokenizer, device):
    """Run DLBacktrace with single-token generation on multiple prompts.
    
    Passes a list of prompts to DLBacktrace, which internally:
    1. Processes each prompt separately (no padding!)
    2. Each prompt gets its own FX context
    3. Averages layer-wise neuron relevance across all prompts
    
    From the outside, it looks like a single call.
    """
    t0 = time.time()
    
    # Prepare list of inputs (no padding - each keeps natural length)
    inputs_list = []
    for prompt in PROMPTS:
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=32)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        inputs_list.append(inputs)
    
    try:
        # Single call with list of inputs - DLBacktrace handles the rest internally
        run = ExplanationRun(
            model=model,
            inputs=inputs_list,  # Pass list instead of batched tensor
            target_spec=GenerationTarget(),
            method=DLBacktraceMethod(config={
                "dl_task": "generation",
                "tokenizer": tokenizer,
                "max_new_tokens": 1,
            }),
            task_type="generation",
            seed=42,
        )
        result = run.execute()
        raw = result["raw"]
        
        # Get aggregated neuron scores
        scores = raw.get_neuron_scores()
        layer_type_map_captured = raw.metadata.get("layer_type_map", {})
        
        # Check multi-prompt info
        multi_prompt_info = raw.metadata.get("multi_prompt_info", {})
        n_seen = multi_prompt_info.get("n_prompts", 1)
        
        elapsed = time.time() - t0
        
        from interpsuite.calibration.runner import CalibrationResult
        cal_result = CalibrationResult(
            neuron_importance=scores,
            n_samples_seen=n_seen,
            method_name="DLBacktrace",
            reduce_mode="mean",
            per_layer_stats={},
            layer_type_map=layer_type_map_captured,
        )
        
        return cal_result, elapsed
        
    except Exception as e:
        print(f"  DLBacktrace failed: {e}")
        raise


# ── Reporting helpers ─────────────────────────────────────────────────────────

def print_distribution(summary, label):
    print(f"\n{'='*72}")
    print(f"[{label}] Layer-wise relevance distribution")
    print(f"{'='*72}")

    # Top-10 layers
    top_layers = summary.top_k_layers(k=10)
    if top_layers:
        max_val = top_layers[0][1]
        print(f"\n  Top-10 layers by importance:")
        for layer, score in top_layers:
            print(f"    {layer:<55s} {score:8.4f}  {_bar(score, max_val, 20)}")

    # Per-kind mass
    total_kind = sum(summary.per_layer_kind.values()) or 1.0
    print(f"\n  Attribution by layer kind:")
    for kind, mass in sorted(summary.per_layer_kind.items(), key=lambda x: -x[1]):
        pct = 100.0 * mass / total_kind
        print(f"    {kind:<20s} {pct:6.1f}%  {_bar(pct, 100, 20)}")

    # Depth profile
    if summary.depth_profile.numel() > 0:
        buckets = ["early", "mid", "late"][:N_DEPTH_BUCKETS]
        n = summary.depth_profile.numel()
        bucket_size = n // N_DEPTH_BUCKETS
        print(f"\n  Depth profile ({N_DEPTH_BUCKETS} buckets):")
        for i, name in enumerate(buckets):
            start = i * bucket_size
            end = start + bucket_size if i < N_DEPTH_BUCKETS - 1 else n
            avg = summary.depth_profile[start:end].mean().item()
            print(f"    {name:<8s} layers {start:2d}-{end-1:2d}  avg importance: {avg:.4f}")

    # Sparsity
    if summary.sparsity_per_layer:
        sp_vals = list(summary.sparsity_per_layer.values())
        mean_sp = sum(sp_vals) / len(sp_vals)
        print(f"\n  Mean sparsity (top-10% mass fraction): {mean_sp:.4f}")
        print(f"  (0=diffuse, 1=fully concentrated in 10% of neurons)")


def main():
    print("=" * 72)
    print(f"InterpSuite — Llama-3.1-8B Method Benchmark")
    print(f"Model: {MODEL_NAME}")
    print(f"Prompts: {len(PROMPTS)}")
    print(f"Methods: IntegratedGradients, LRP, DLBacktrace")
    print("=" * 72)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")

    # Load model
    print("Loading model...")
    model, tokenizer = load_model(device)
    print(f"  {MODEL_NAME} loaded ({sum(p.numel() for p in model.parameters())/1e9:.1f}B params)\n")

    # ── Run 3 methods ──────────────────────────────────────────────────────────
    # ORDER MATTERS: DLBacktrace uses torch.fx tracing which breaks if LRP's
    # monkey_patch has already been applied (permanent model modification).
    # So: DLBacktrace first → IG (gradient-based, safe) → LRP last.
    timings = {}
    cal_results = {}

    print("Running DLBacktrace (must run before LRP — LRP monkey-patches model)...")
    try:
        cal_results["DLB"], timings["DLB"] = run_dlb(model, tokenizer, device)
        print(f"  DLB done — {timings['DLB']:.1f}s, {cal_results['DLB'].n_samples_seen} samples")
    except Exception as e:
        msg = str(e)
        if "library is required" in msg or "ImportError" in msg or "ModuleNotFound" in msg:
            print("  DLBacktrace skipped: it cannot run here (see interpsuite.dlbacktrace_status())")
        elif any(x in msg for x in ["wrap_with_set_grad_enabled", "Dim with inconsistent", "Cannot convert type", "detach", "UNHANDLED OPERATION"]):
            print(f"  DLBacktrace: torch.fx limitation with large causal LMs (Llama 8B+)")
            print(f"    Works for smaller models or text-classification tasks. Use IG/LRP for now.")
        else:
            print(f"  DLBacktrace failed: {type(e).__name__}")
        cal_results["DLB"] = None

    print("Running IntegratedGradients...")
    try:
        cal_results["IG"], timings["IG"] = run_ig(model, tokenizer, device)
        print(f"  IG done — {timings['IG']:.1f}s, {cal_results['IG'].n_samples_seen} samples")
    except Exception as e:
        print(f"  IG failed: {e}")
        cal_results["IG"] = None

    print("Running LRP (applies permanent monkey_patch — must run last)...")
    try:
        cal_results["LRP"], timings["LRP"] = run_lrp(model, tokenizer, device)
        print(f"  LRP done — {timings['LRP']:.1f}s, {cal_results['LRP'].n_samples_seen} samples")
    except Exception as e:
        print(f"  LRP failed: {e}")
        cal_results["LRP"] = None

    # ── Build summaries ────────────────────────────────────────────────────────
    summaries = {}
    for method_key, cal in cal_results.items():
        if cal is None:
            continue
        try:
            summaries[method_key] = build_summary(
                cal, model_name=method_key, n_depth_buckets=N_DEPTH_BUCKETS
            )
        except Exception as e:
            print(f"  build_summary failed for {method_key}: {e}")

    # ── Per-method distribution reports ───────────────────────────────────────
    for method_key, summary in summaries.items():
        print_distribution(summary, method_key)

    # ── Pairwise method agreement ──────────────────────────────────────────────
    if len(summaries) >= 2:
        print(f"\n{'='*72}")
        print("Pairwise method agreement (cosine similarity of fingerprints)")
        print("  1.0 = identical attribution structure, 0.0 = completely different")
        print(f"{'='*72}")
        try:
            agreement_df = compare_summaries(summaries, metric="cosine")
            print(f"\n{agreement_df.round(3).to_string()}")
        except Exception as e:
            print(f"  compare_summaries failed: {e}")

    # ── Runtime benchmark ──────────────────────────────────────────────────────
    print(f"\n{'='*72}")
    print("Runtime benchmark")
    print(f"{'='*72}")
    print(f"\n  {'Method':<20s} {'Time(s)':<12s} {'s/prompt':<12s} {'Notes'}")
    print("  " + "-" * 60)
    for method_key, t in timings.items():
        spp = t / len(PROMPTS)
        notes = {
            "IG":  f"n_steps={IG_STEPS}, gradient-based, 1 token",
            "LRP": "LXT backend, 1 token",
            "DLB": "trace-based, 1 token",
        }.get(method_key, "")
        print(f"  {method_key:<20s} {t:<12.1f} {spp:<12.2f} {notes}")

    # ── Layer statistics (total layers and non-zero layers) ───────────────────
    print(f"\n{'='*72}")
    print("Layer statistics (aggregated neuron importance)")
    print(f"{'='*72}")
    print("  Note: Checking aggregated data across all prompts")
    
    layer_stats = {}
    for method_key, cal in cal_results.items():
        if cal is None:
            continue
        
        # Use aggregated neuron_importance (consistent across all methods)
        neuron_data = cal.neuron_importance
        
        if neuron_data:
            total_layers = len(neuron_data)
            # Count non-zero layers (threshold at 1e-9 for numerical stability)
            nonzero_layers = sum(
                1 for tensor in neuron_data.values()
                if isinstance(tensor, torch.Tensor) and tensor.abs().sum().item() > 1e-9
            )
            zero_layers = total_layers - nonzero_layers
            nonzero_pct = (nonzero_layers / total_layers * 100) if total_layers > 0 else 0.0
            
            layer_stats[method_key] = {
                'total': total_layers,
                'nonzero': nonzero_layers,
                'zero': zero_layers,
                'pct': nonzero_pct
            }
    
    if layer_stats:
        print(f"\n  {'Method':<12} {'Total Layers':<15} {'Non-Zero':<12} {'Zero':<12} {'Non-Zero %':<12}")
        print("  " + "-" * 70)
        for method_key in ['DLB', 'IG', 'LRP']:  # Consistent ordering
            if method_key in layer_stats:
                stats = layer_stats[method_key]
                print(f"  {method_key:<12} {stats['total']:<15} {stats['nonzero']:<12} {stats['zero']:<12} {stats['pct']:<11.1f}%")
        
        # Consistency check
        totals = [s['total'] for s in layer_stats.values()]
        if len(set(totals)) == 1:
            print(f"\n  All methods: {totals[0]} total layers (consistent)")
        else:
            print(f"\n  Layer counts differ across methods:")
            for method_key in ['DLB', 'IG', 'LRP']:
                if method_key in layer_stats:
                    print(f"     {method_key}: {layer_stats[method_key]['total']} layers")
        
        # Check for healthy non-zero percentages
        pcts = [s['pct'] for s in layer_stats.values()]
        avg_pct = sum(pcts) / len(pcts)
        print(f"  Average non-zero: {avg_pct:.1f}%")
        
        if all(p > 5 for p in pcts):
            print(f"  All methods have healthy non-zero percentages (>5%)")
        else:
            print(f"  Some methods have low non-zero percentages (<5%)")
            for method_key in ['DLB', 'IG', 'LRP']:
                if method_key in layer_stats and layer_stats[method_key]['pct'] < 5:
                    print(f"     {method_key}: {layer_stats[method_key]['pct']:.1f}%")
    else:
        print("\n  No layer statistics available")

    # ── Method selection summary ───────────────────────────────────────────────
    print(f"\n{'='*72}")
    print("Method selection summary")
    print(f"{'='*72}")

    header = f"  {'Method':<8} {'Top layer':<40} {'MLP%':>6} {'Attn%':>6} {'Sparsity':>10} {'Time(s)':>8}"
    print(f"\n{header}")
    print("  " + "-" * 82)

    recommendations = {
        "IG":  "Most faithful (path-integral axioms). Slowest. Use for final analysis.",
        "LRP": "Fast, propagation-based. No RoPE-aware on std Llama. Good for layer ranking.",
        "DLB": "torch.fx export limitation: not supported for large causal LMs (Llama 8B+). Use for smaller models/text-classification.",
    }

    for method_key, summary in summaries.items():
        top = summary.top_k_layers(k=1)
        top_layer = top[0][0].split(".")[-1][:38] if top else "N/A"
        mlp_pct = 100.0 * summary.per_layer_kind.get("MLP", 0) / max(sum(summary.per_layer_kind.values()), 1e-9)
        attn_pct = 100.0 * summary.per_layer_kind.get("Attention", 0) / max(sum(summary.per_layer_kind.values()), 1e-9)
        sp_vals = list(summary.sparsity_per_layer.values())
        mean_sp = sum(sp_vals) / len(sp_vals) if sp_vals else float("nan")
        t = timings.get(method_key, float("nan"))
        print(f"  {method_key:<8} {top_layer:<40} {mlp_pct:>5.1f}% {attn_pct:>5.1f}% {mean_sp:>10.3f} {t:>8.1f}")

    print()
    for method_key, rec in recommendations.items():
        if method_key in summaries:
            print(f"  {method_key}: {rec}")

    print(f"\n{'='*72}")
    print("Done.")
    print(f"{'='*72}")


if __name__ == "__main__":
    main()
