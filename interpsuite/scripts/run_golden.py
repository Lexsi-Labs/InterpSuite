import torch
import os
import uuid
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoImageProcessor
from interpsuite.adapters.model_adapter import ModelAdapter
from interpsuite.adapters.data_adapter import DataAdapter
from interpsuite.core.target import LogitTarget, GenerationTarget
from interpsuite.core.run import ExplanationRun
from interpsuite.core.methods.relevance import DLBacktraceMethod
from interpsuite.storage.artifact_manager import ArtifactManager
from interpsuite.storage.manifest import RunManifest
from interpsuite.evaluation.run_metrics import run_evaluation

def run_dlbacktrace_text_classification():
    """
    Golden run for DLBacktrace text classification.
    Requirement: Explicit dl_task, TargetSpec metadata-only.
    """
    print("\n" + "="*60)
    print("DLBacktrace Text Classification Golden Run")
    print("="*60)
    
    # 1. Setup Model and Data
    model_name = "textattack/bert-base-uncased-SST-2"
    # Use ModelAdapter.load_model for auditability
    model = ModelAdapter.load_model(
        model_name,
        task="text-classification",
        device="cpu"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    sentence = "This movie is fantastic and I loved every moment!"
    inputs = tokenizer(sentence, return_tensors="pt")
    
    # 2. Define Target (metadata-only for DLBacktrace)
    target_spec = LogitTarget(class_idx=1)
    
    # 3. Initialize DLBacktrace with explicit task
    config = {
        "dl_task": "text-classification",  # MANDATORY: Explicit task
        "debug": False
    }
    method = DLBacktraceMethod(config=config)
    
    # 4. Run Explanation
    run_id = f"golden-dlbacktrace-text-{uuid.uuid4().hex[:8]}"
    print(f"Run ID: {run_id}")
    
    run = ExplanationRun(
        model=model,
        inputs=inputs,
        target_spec=target_spec,
        method=method,
        task_type="text-classification",
        seed=42
    )
    
    results = run.execute()
    raw = results["raw"]
    canonical = results["canonical"]
    resource_usage = results["resource_usage"]  # Capture resource_usage

    # Run sanity/faithfulness metrics for golden run (numeric_validity + deletion_curve)
    evaluation_config = {
        "sanity_checks": {"numeric_validity": True, "sensitivity": True, "deletion_curve": True, "insertion_curve": False, "randomization": False},
        "faithfulness": {"deletion_steps": 10, "insertion_steps": 10},
    }
    run_metrics = run_evaluation(results, model, inputs, "text-classification", evaluation_config, tokenizer=tokenizer)
    results["metrics"] = run_metrics
    
    # 5. Verify Semantics (with assertions - Issue 2.1 fix)
    print("\nVerifying DLBacktrace semantics:")
    assert raw.target_scalar_value is None, "target_scalar_value must be None"
    assert "input_ids" in raw.values, "RawOutput must have 'input_ids' key"
    assert canonical.feature_space == "token", "feature_space must be 'token'"
    assert raw.metadata.get("target_semantics_applied") is False, "target_semantics_applied must be False"
    assert raw.metadata.get("dl_task") == "text-classification", "dl_task must be 'text-classification'"
    print(f"  target_scalar_value is None")
    print(f"  RawOutput has 'input_ids'")
    print(f"  CanonicalOutput feature_space: {canonical.feature_space}")
    print(f"  CanonicalOutput shape: {canonical.values.shape}")
    print(f"  Audit: target_semantics_applied={raw.metadata.get('target_semantics_applied')}")
    print(f"  Audit: dl_task={raw.metadata.get('dl_task')}")
    
    # 6. Save Results
    storage = ArtifactManager("./golden_run_results")
    model_hash = ModelAdapter.get_model_hash(model)
    model_arch_hash = ModelAdapter.get_model_arch_hash(model)
    input_hash = DataAdapter.get_input_hash(inputs, "text-classification", length=16)
    
    manifest = RunManifest(
        run_id=run_id,
        task_type="text-classification",
        model_name=model_name,
        model_hash=model_hash,
        model_arch_hash=model_arch_hash,  # Store architecture hash
        input_hash=input_hash,
        seed=42,
        target_spec={"class_idx": 1, "type": "LogitTarget"},
        method_config=config,
        metrics={**run_metrics, "dl_task": "text-classification"},
    )
    
    # Pass resource_usage to save_run
    storage.save_run(manifest, raw, canonical, resource_usage=resource_usage)
    print(f"\nResults saved to ./golden_run_results/{run_id}")
    
    return run_id, raw, canonical


def run_dlbacktrace_image_classification():
    """
    Golden run for DLBacktrace image classification.
    Requirement: Explicit dl_task, pixel-level relevance preservation.
    Issue 2.2 fix: Enforce (C, H, W) shape for v1.
    """
    print("\n" + "="*60)
    print("DLBacktrace Image Classification Golden Run")
    print("="*60)
    
    try:
        from PIL import Image
        import requests
        from io import BytesIO
    except ImportError:
        print("Skipping image classification (PIL/requests not installed)")
        return None, None, None
    
    # 1. Setup Model and Data
    model_name = "google/vit-base-patch16-224"
    # Use ModelAdapter.load_model for auditability
    model = ModelAdapter.load_model(
        model_name,
        task="image-classification",
        device="cpu"
    )
    processor = AutoImageProcessor.from_pretrained(model_name)
    
    # Load a sample image
    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    try:
        response = requests.get(url, timeout=5)
        image = Image.open(BytesIO(response.content))
    except:
        # (optional): Skip run if download fails
        # DLBacktrace graph tracing depends on real model preprocessing
        # A raw tensor bypasses the processor's normalization & resizing
        print("Could not download image, skipping image golden run")
        return None, None, None
    
    inputs = processor(image, return_tensors="pt")
    
    # 2. Define Target (metadata-only for DLBacktrace)
    target_spec = LogitTarget(class_idx=0)
    
    # 3. Initialize DLBacktrace with explicit task
    config = {
        "dl_task": "image-classification",  # MANDATORY: Explicit task
        "debug": False
    }
    method = DLBacktraceMethod(config=config)
    
    # 4. Run Explanation
    run_id = f"golden-dlbacktrace-image-{uuid.uuid4().hex[:8]}"
    print(f"Run ID: {run_id}")
    
    run = ExplanationRun(
        model=model,
        inputs=inputs,
        target_spec=target_spec,
        method=method,
        task_type="image-classification",
        seed=42
    )
    
    results = run.execute()
    raw = results["raw"]
    canonical = results["canonical"]
    resource_usage = results["resource_usage"]  # Capture resource_usage
    
    # 5. Verify Semantics (with assertions - Issue 2.2 fix)
    print("\nVerifying DLBacktrace semantics:")
    assert raw.target_scalar_value is None, "target_scalar_value must be None"
    assert "pixel_values" in raw.values, "RawOutput must have 'pixel_values' key"
    assert canonical.feature_space == "pixel", "feature_space must be 'pixel'"
    assert canonical.values.ndim == 3, f"Expected (C, H, W) shape, got {canonical.values.shape}"
    assert raw.metadata.get("target_semantics_applied") is False, "target_semantics_applied must be False"
    assert raw.metadata.get("dl_task") == "image-classification", "dl_task must be 'image-classification'"
    assert canonical.provenance.get("channel_semantics") == "preserved", "Channel semantics must be preserved"
    print(f"  target_scalar_value is None")
    print(f"  RawOutput has 'pixel_values'")
    print(f"  CanonicalOutput feature_space: {canonical.feature_space}")
    print(f"  CanonicalOutput shape (C, H, W): {canonical.values.shape}")
    print(f"  Channel semantics preserved: {canonical.provenance.get('channel_semantics')}")
    print(f"  Audit: target_semantics_applied={raw.metadata.get('target_semantics_applied')}")
    print(f"  Audit: dl_task={raw.metadata.get('dl_task')}")
    
    # 6. Save Results
    storage = ArtifactManager("./golden_run_results")
    model_hash = ModelAdapter.get_model_hash(model)
    model_arch_hash = ModelAdapter.get_model_arch_hash(model)
    input_hash = DataAdapter.get_input_hash(inputs, "image-classification", length=16)
    
    manifest = RunManifest(
        run_id=run_id,
        task_type="image-classification",
        model_name=model_name,
        model_hash=model_hash,
        model_arch_hash=model_arch_hash,  # Store architecture hash
        input_hash=input_hash,
        seed=42,
        target_spec={"class_idx": 0, "type": "LogitTarget"},
        method_config=config,
        metrics={"dl_task": "image-classification"}
    )
    
    # Pass resource_usage to save_run
    storage.save_run(manifest, raw, canonical, resource_usage=resource_usage)
    print(f"\nResults saved to ./golden_run_results/{run_id}")
    
    return run_id, raw, canonical


def run_dlbacktrace_generation():
    """
    Golden run for DLBacktrace generation.
    Requirement: Explicit dl_task, relevance_trace per generated token.
    Issue 2.3 fix: Use GenerationTarget (not placeholder LogitTarget).
    """
    print("\n" + "="*60)
    print("DLBacktrace Generation Golden Run")
    print("="*60)
    
    try:
        from transformers import AutoModelForCausalLM
    except ImportError:
        print("Skipping generation (transformers not installed)")
        return None, None, None
    
    # 1. Setup Model and Data
    model_name = "gpt2"
    # Use ModelAdapter.load_model for auditability
    model = ModelAdapter.load_model(
        model_name,
        task="generation",
        device="cpu"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    prompt = "The quick brown fox"
    inputs = tokenizer(prompt, return_tensors="pt")
    
    # 2. Define Target (Issue 2.3 fix: Use GenerationTarget, not placeholder)
    target_spec = GenerationTarget()
    
    # 3. Initialize DLBacktrace with explicit task
    config = {
        "dl_task": "generation",  # MANDATORY: Explicit task
        "tokenizer": tokenizer,
        "max_new_tokens": 3,
        "dlb_tokens_count": 2,
        "temperature": 0.7,
        "top_p": 0.9,
        "debug": False
    }
    method = DLBacktraceMethod(config=config)
    
    # 4. Run Explanation
    run_id = f"golden-dlbacktrace-gen-{uuid.uuid4().hex[:8]}"
    print(f"Run ID: {run_id}")
    
    run = ExplanationRun(
        model=model,
        inputs=inputs,
        target_spec=target_spec,
        method=method,
        task_type="generation",
        seed=42
    )
    
    results = run.execute()
    raw = results["raw"]
    canonical = results["canonical"]
    resource_usage = results["resource_usage"]  # Capture resource_usage
    
    # 5. Verify Semantics (with assertions - Issue 2.3 fix)
    print("\nVerifying DLBacktrace semantics:")
    assert raw.target_scalar_value is None, "target_scalar_value must be None"
    assert "input_ids" in raw.values, "RawOutput must have 'input_ids' key"
    assert canonical.feature_space == "token", "feature_space must be 'token'"
    assert raw.metadata.get("target_semantics_applied") is False, "target_semantics_applied must be False"
    assert raw.metadata.get("dl_task") == "generation", "dl_task must be 'generation'"
    print(f"  target_scalar_value is None")
    print(f"  RawOutput has 'input_ids'")
    print(f"  CanonicalOutput feature_space: {canonical.feature_space}")
    print(f"  CanonicalOutput shape: {canonical.values.shape}")
    print(f"  Audit: target_semantics_applied={raw.metadata.get('target_semantics_applied')}")
    print(f"  Audit: dl_task={raw.metadata.get('dl_task')}")
    
    # 6. Save Results
    storage = ArtifactManager("./golden_run_results")
    model_hash = ModelAdapter.get_model_hash(model)
    model_arch_hash = ModelAdapter.get_model_arch_hash(model)
    input_hash = DataAdapter.get_input_hash(inputs, "generation", length=16)
    
    manifest = RunManifest(
        run_id=run_id,
        task_type="generation",
        model_name=model_name,
        model_hash=model_hash,
        model_arch_hash=model_arch_hash,  # Store architecture hash
        input_hash=input_hash,
        seed=42,
        target_spec={"type": "GenerationTarget"},
        method_config=config,
        metrics={"dl_task": "generation"}
    )
    
    # Pass resource_usage to save_run
    storage.save_run(manifest, raw, canonical, resource_usage=resource_usage)
    print(f"\nResults saved to ./golden_run_results/{run_id}")
    
    return run_id, raw, canonical


def run_golden():
    """
    Executes golden runs for all three DLBacktrace tasks.
    """
    print("\n" + "="*60)
    print("InterpSuite DLBacktrace Golden Runs")
    print("="*60)
    
    results = {}
    
    # Text Classification
    try:
        text_id, text_raw, text_canonical = run_dlbacktrace_text_classification()
        results["text-classification"] = (text_id, text_raw, text_canonical)
    except Exception as e:
        print(f"Error in text classification: {e}")
        import traceback
        traceback.print_exc()
    
    # Image Classification
    try:
        image_id, image_raw, image_canonical = run_dlbacktrace_image_classification()
        results["image-classification"] = (image_id, image_raw, image_canonical)
    except Exception as e:
        print(f"Error in image classification: {e}")
        import traceback
        traceback.print_exc()
    
    # Generation
    try:
        gen_id, gen_raw, gen_canonical = run_dlbacktrace_generation()
        results["generation"] = (gen_id, gen_raw, gen_canonical)
    except Exception as e:
        print(f"Error in generation: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*60)
    print("Golden Runs Complete")
    print("="*60)
    print(f"Completed tasks: {list(results.keys())}")
    
    return results

if __name__ == "__main__":
    run_golden()
