#!/usr/bin/env python3
"""
InterpSuite multi-model check: run explanations across SOTA / recent model families.

Covers:
- Generation: GPT-2, Qwen2.5 (small), optional LLaMA/TinyLlama
- Classification: BERT, RoBERTa, DeBERTa (encoder SOTA)
- MoE: optional (DLBacktrace + is_moe) – Qwen1.5-MoE or similar
- Multimodal: optional – vision-language (BLIP/LLaVA-style) load + forward check

Run from repo root: python examples/scale/22_multi_model_check.py
Use --quick to only run GPT-2 + BERT. Use --no-moe --no-multimodal to skip heavy deps.
"""
import argparse
import sys

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
)

from interpsuite import Saliency, ExplanationRun, DataAdapter
from interpsuite.core.target import LogitTarget, MaxLogitTarget, GenerationTarget

# -----------------------------------------------------------------------------
# Model configs: (key, name, model_id, task, max_length)
# Use small/fast models so the script can run in reasonable time.
# -----------------------------------------------------------------------------
GENERATION_MODELS = [
    ("gpt2", "GPT-2", "gpt2", 64),
    ("qwen2.5_0.5b", "Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct", 64),
    ("tinyllama", "TinyLlama-1.1B", "TinyLlama/TinyLlama-1.1B-Chat-v1.0", 64),
]

CLASSIFICATION_MODELS = [
    ("bert_sst", "BERT SST-2", "textattack/bert-base-uncased-SST-2", 128),
    ("distilbert_sst", "DistilBERT SST-2", "distilbert-base-uncased-finetuned-sst-2-english", 128),
    ("roberta_large_mnli", "RoBERTa-large-MNLI", "FacebookAI/roberta-large-mnli", 128),
]

# MoE: DLBacktrace runs only on an NVIDIA GPU machine with the CUDA toolkit (see interpsuite.dlbacktrace_status()).
# Uncomment one line to run DLB with is_moe=True
MOE_MODELS = [
    # ("qwen1.5_moe", "Qwen1.5-MoE-A2.7B", "Qwen/Qwen1.5-MoE-A2.7B", 32),
]

PROMPT_GENERATION = "The capital of France is"
SENTENCE_CLASSIFICATION = "I absolutely love this movie and recommend it."


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def check_generation(model_id: str, name: str, max_length: int, device: str) -> bool:
    """Run Saliency generation explanation for one causal LM."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_id)
        model.eval()
        model.to(device)
        inputs = tokenizer(
            PROMPT_GENERATION,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        target = MaxLogitTarget()
        method = Saliency(config={})
        run = ExplanationRun(
            model=model,
            inputs=inputs,
            target_spec=target,
            method=method,
            task_type="generation",
            seed=42,
        )
        result = run.execute()
        rel = result["canonical"].values
        assert rel.shape[0] == inputs["input_ids"].shape[1]
        return True
    except Exception as e:
        print(f"    FAIL: {e}")
        return False


def check_classification(model_id: str, name: str, max_length: int, device: str) -> bool:
    """Run Saliency text classification for one encoder model."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSequenceClassification.from_pretrained(model_id)
        model.eval()
        model.to(device)
        inputs = tokenizer(
            SENTENCE_CLASSIFICATION,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = model(**inputs).logits
        pred_class = logits.argmax(dim=-1).item()
        target = LogitTarget(class_idx=pred_class)
        method = Saliency(config={})
        run = ExplanationRun(
            model=model,
            inputs=inputs,
            target_spec=target,
            method=method,
            task_type="text-classification",
            seed=42,
        )
        result = run.execute()
        rel = result["canonical"].values
        assert rel.shape[0] == inputs["input_ids"].shape[1]
        return True
    except Exception as e:
        print(f"    FAIL: {e}")
        return False


def check_moe_generation(model_id: str, name: str, device: str) -> bool:
    """Optional: MoE generation with DLBacktrace (GPU machine only; see interpsuite.dlbacktrace_status())."""
    try:
        from interpsuite.core.methods.relevance import DLBacktraceMethod
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_id)
        model.eval()
        model.to(device)
        inputs = tokenizer(
            PROMPT_GENERATION,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=32,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        method = DLBacktraceMethod(config={
            "dl_task": "generation",
            "tokenizer": tokenizer,
            "max_new_tokens": 2,
            "is_moe": True,
        })
        run = ExplanationRun(
            model=model,
            inputs=inputs,
            target_spec=GenerationTarget(),
            method=method,
            task_type="generation",
            seed=42,
        )
        result = run.execute()
        assert "relevance_trace" in result["raw"].values or "input_ids" in result["raw"].values
        return True
    except ImportError as e:
        print(f"    SKIP (dl-backtrace): {e}")
        return False
    except Exception as e:
        print(f"    FAIL: {e}")
        return False


def check_multimodal_forward() -> bool:
    """Optional: load small vision-language model (BLIP) and run one forward. Attribution for VL is model-specific."""
    try:
        from transformers import BlipProcessor, BlipForConditionalGeneration
        from PIL import Image
        import numpy as np
        model_id = "Salesforce/blip-image-captioning-base"
        processor = BlipProcessor.from_pretrained(model_id)
        model = BlipForConditionalGeneration.from_pretrained(model_id)
        model.eval()
        img = Image.fromarray((np.random.rand(224, 224, 3) * 255).astype("uint8"))
        inputs = processor(images=img, text="a photo of", return_tensors="pt")
        with torch.no_grad():
            _ = model(**inputs)
        return True
    except ImportError as e:
        print(f"    SKIP (transformers): {e}")
        return False
    except Exception as e:
        print(f"    FAIL: {e}")
        return False


def main():
    p = argparse.ArgumentParser(description="InterpSuite multi-model check (SOTA / MoE / multimodal)")
    p.add_argument("--quick", action="store_true", help="Only GPT-2 + BERT")
    p.add_argument("--no-moe", action="store_true", help="Skip MoE (DLBacktrace)")
    p.add_argument("--no-multimodal", action="store_true", help="Skip multimodal (BLIP) attribution check")
    args = p.parse_args()
    device = _device()

    print("=" * 60)
    print("InterpSuite multi-model check (generation + classification + optional MoE/multimodal)")
    print("=" * 60)
    print(f"Device: {device}\n")

    results = {}

    # --- Generation (causal LMs) ---
    print("--- Generation (causal LM) ---")
    gen_list = [GENERATION_MODELS[0]] if args.quick else GENERATION_MODELS
    for (key, name, model_id, max_len) in gen_list:
        print(f"  {name} ({model_id})...")
        ok = check_generation(model_id, name, max_len, device)
        results[f"gen_{key}"] = ok
        print(f"    {'OK' if ok else 'FAIL'}")

    # --- Classification (encoders: BERT, RoBERTa, DeBERTa) ---
    print("\n--- Classification (encoder) ---")
    clf_list = [CLASSIFICATION_MODELS[0]] if args.quick else CLASSIFICATION_MODELS
    for (key, name, model_id, max_len) in clf_list:
        print(f"  {name} ({model_id})...")
        ok = check_classification(model_id, name, max_len, device)
        results[f"clf_{key}"] = ok
        print(f"    {'OK' if ok else 'FAIL'}")

    # --- MoE (optional) ---
    if not args.no_moe and MOE_MODELS:
        print("\n--- MoE (DLBacktrace) ---")
        for (key, name, model_id, max_len) in MOE_MODELS:
            print(f"  {name} ({model_id})...")
            ok = check_moe_generation(model_id, name, device)
            results[f"moe_{key}"] = ok
            print(f"    {'OK' if ok else 'FAIL'}")
    elif not args.no_moe:
        print("\n--- MoE: no models in MOE_MODELS (add Qwen1.5-MoE etc. to enable) ---")

    # --- Multimodal (optional forward-only) ---
    if not args.no_multimodal:
        print("\n--- Multimodal (vision-language forward check) ---")
        print("  BLIP-2 / LLaVA-style...")
        ok = check_multimodal_forward()
        results["multimodal_forward"] = ok
        print(f"    {'OK' if ok else 'FAIL'}")

    # --- Summary ---
    print("\n" + "=" * 60)
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    print(f"Result: {passed}/{total} checks passed")
    for k, v in results.items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    print("=" * 60)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
