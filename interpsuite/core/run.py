"""ExplanationRun — orchestrates a single reproducible attribution experiment."""

import logging
import torch
import time
from typing import Dict, Any, Optional, Union
from dataclasses import dataclass

from interpsuite.core.target import TargetSpec, GenerationTarget
from interpsuite.core.output import RawOutput, CanonicalOutput
from interpsuite.core.projection import CanonicalProjector
from interpsuite.core.monitor import ResourceMonitor
from interpsuite.core.modality import normalize_task_name as _normalize_task_name
from interpsuite.core.generation import GenerationConfig
from interpsuite.core.methods.base import AttributionMethod  # canonical ABC
from interpsuite.utils.seeding import set_seed  # canonical implementation

logger = logging.getLogger(__name__)


class ExplanationRun:
    """
    Orchestrates a single explanation experiment.
    
    Acts as the 'experimental unit' that bundles all components required
    for a reproducible and auditable attribution run.
    """
    
    @staticmethod
    def _normalize_task_name(task_type: str) -> str:
        """Normalize task name to canonical form (single source: modality registry)."""
        return _normalize_task_name(task_type)
    
    def __init__(
        self,
        model: torch.nn.Module,
        inputs: Dict[str, torch.Tensor],
        target_spec: TargetSpec,
        method: AttributionMethod,
        task_type: str,
        seed: Optional[int] = 42,
        metadata: Optional[Dict[str, Any]] = None,
        tokenizer: Optional[Any] = None,
        generation_config: Optional[GenerationConfig] = None
    ):
        self.model = model
        self.inputs = inputs
        self.target_spec = target_spec
        self.method = method
        self.task_type = task_type
        self.seed = seed
        self.metadata = metadata or {}
        self.tokenizer = tokenizer
        self.generation_config = generation_config
        
        # Normalize task_type so checks use canonical form (e.g. "text_generation" -> "generation")
        normalized_task = self._normalize_task_name(self.task_type)
        
        # Validation for sequential attribution
        if self.generation_config is not None:
            if self.tokenizer is None:
                raise ValueError(
                    "Sequential attribution requires 'tokenizer' parameter. "
                    "Pass the tokenizer used to encode the inputs."
                )
            if normalized_task != "generation":
                raise ValueError(
                    f"Sequential attribution only supports task_type='generation', got '{task_type}'"
                )
            self.generation_config.validate()
        
        # Issue 1 Fix: Use capability flag instead of string matching
        # This is extensible and respects the plugin architecture
        if getattr(self.method, "requires_target_spec", True):
            self.target_spec.validate_task(self.task_type)
        
        # Enforce GenerationTarget for generation tasks
        # But only for non-scalar methods (requires_target_spec == False)
        # Scalar targets are invalid for DLBacktrace generation
        if (normalized_task == "generation" and 
            not getattr(self.method, "requires_target_spec", True) and
            not isinstance(self.target_spec, GenerationTarget)):
            raise ValueError(
                "Generation tasks must use GenerationTarget. "
                "Scalar targets (LogitTarget, LogProbTarget, etc.) are invalid for DLBacktrace generation. "
                f"Got: {type(self.target_spec).__name__}"
            )


    def execute(self) -> Dict[str, Union[RawOutput, CanonicalOutput]]:
        """
        Executes the explanation run for a single sample.

        If inputs have batch_size > 1, use batch_execute() instead.

        Returns:
            dict: Result dictionary containing:

            - `raw`: `RawOutput` (method-native, immutable)
            - `canonical`: `CanonicalOutput` (standardized projection)
            - `resource_usage`: Resource statistics dict
        """
        from interpsuite.utils.device import assert_gpu_supported
        assert_gpu_supported(self.model)  # a clear error instead of a stalled run on a card torch cannot use
        if self.seed is not None:
            set_seed(self.seed)

        # Route based on generation_config presence
        if self.generation_config is not None:
            result = self._execute_sequential()
        else:
            result = self._execute_single()
        self._record_input_hash(result["raw"])
        return result

    def _record_input_hash(self, raw: RawOutput) -> None:
        """Store a hash of the model inputs in ``raw.metadata["input_hash"]``; saved runs take it from there."""
        try:
            from interpsuite.adapters.data_adapter import DataAdapter
            if isinstance(raw.metadata, dict):
                raw.metadata["input_hash"] = DataAdapter.get_input_hash(self.inputs, self.task_type)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:  # unknown task or no primary input tensor
            logger.debug("No input hash recorded: %s", exc)

    @staticmethod
    def batch_execute(
        model: torch.nn.Module,
        inputs: Dict[str, torch.Tensor],
        target_spec: 'TargetSpec',
        method: 'AttributionMethod',
        task_type: str,
        seed: Optional[int] = 42,
        metadata: Optional[Dict[str, Any]] = None,
        tokenizer: Optional[Any] = None,
    ) -> list:
        """
        Run attribution on batched inputs, processing one sample at a time.

        Accepts inputs with batch_size >= 1 and runs ExplanationRun.execute()
        individually for each sample in the batch. This ensures compatibility
        with all methods (some don't support true batching) while providing
        a convenient batched API.

        Args:
            model: PyTorch model
            inputs: Batched model inputs (batch_size >= 1 along dim 0)
            target_spec: Target specification (applied to each sample)
            method: Attribution method instance
            task_type: Task type string
            seed: Random seed (incremented per sample for diversity)
            metadata: Optional metadata dict
            tokenizer: Optional tokenizer for text tasks

        Returns:
            List of result dicts, one per sample in the batch.
            Each dict has 'raw', 'canonical', 'resource_usage' keys.

        Example:
            ```python
            inputs = tokenizer(["sentence 1", "sentence 2"], return_tensors="pt", padding=True)
            results = ExplanationRun.batch_execute(
                model=model, inputs=inputs, target_spec=LogitTarget(class_idx=1),
                method=Saliency(), task_type="text-classification",
            )
            for i, r in enumerate(results):
                print(f"Sample {i}: {r['canonical'].values}")
            ```
        """
        # Determine batch size from first tensor in inputs
        first_tensor = next(iter(inputs.values()))
        batch_size = first_tensor.shape[0]

        results = []
        for i in range(batch_size):
            # Slice single sample from batch
            single_inputs = {
                k: v[i:i+1] for k, v in inputs.items()
            }

            # Use per-sample seed for reproducibility
            sample_seed = seed + i if seed is not None else None

            run = ExplanationRun(
                model=model,
                inputs=single_inputs,
                target_spec=target_spec,
                method=method,
                task_type=task_type,
                seed=sample_seed,
                metadata=metadata,
                tokenizer=tokenizer,
            )
            results.append(run.execute())

        return results
    
    def _execute_single(self) -> Dict[str, Union[RawOutput, CanonicalOutput]]:
        """Execute single-token attribution (current behavior)."""
        # Use method-aware preparation (handles gradient enabling)
        # Note: For DLBacktrace, skip preparation as it handles everything internally
        # DLBacktrace doesn't need gradients and manages its own device placement
        if getattr(self.method, "requires_gradients", True):
            from interpsuite.adapters.model_adapter import ModelAdapter
            ModelAdapter.prepare_for_explanation(self.model, method=self.method)
        
        monitor = ResourceMonitor()
        
        # 1. Run the method to get RawOutput (Monitored). Pass task_type so methods can pick modality when inputs have both (e.g. multimodal).
        with monitor:
            raw_output = self.method.explain(self.model, self.inputs, self.target_spec,
                                             task_type=self.task_type,
                                             tokenizer=self.tokenizer)
        
        # Audit metadata (mandatory)
        # Record whether target semantics were actually applied by the method.
        # For DLBacktrace: target_scalar_value is None, so target_semantics_applied = False
        # For gradient/LRP: target_scalar_value is float, so target_semantics_applied = True
        target_semantics_applied = raw_output.target_scalar_value is not None
        
        # Normalize task_type to canonical form
        canonical_task_type = self._normalize_task_name(self.task_type)
        
        # Update metadata with audit signals
        audit_metadata = {
            "task_type": canonical_task_type,
            "target_spec_type": type(self.target_spec).__name__,
            "target_semantics_applied": target_semantics_applied,
        }
        
        # Issue 2 & 3 Fix: Add DLBacktrace-specific audit signals (once, not duplicated)
        # Also validate task_type matches dl_task for semantic consistency
        if not getattr(self.method, "requires_target_spec", True):
            # This is DLBacktrace (or similar non-scalar method)
            dl_task = self.method.config.get("dl_task") if self.method.config else None
            # Normalize dl_task to canonical form
            if dl_task:
                dl_task = self._normalize_task_name(dl_task)
            audit_metadata["dl_task"] = dl_task
            audit_metadata["dlbacktrace_note"] = (
                "TargetSpec is metadata-only for DLBacktrace. "
                "DLBacktrace explains task-level behavior via run_task, not scalar targets."
            )
            
            # Issue 3 Fix: Enforce task_type matches dl_task
            if dl_task and canonical_task_type != dl_task:
                raise RuntimeError(
                    f"Semantic mismatch: task_type='{canonical_task_type}' != dl_task='{dl_task}'. "
                    f"These must match for DLBacktrace runs."
                )
        
        # Merge audit metadata into raw_output.metadata
        # Note: RawOutput is frozen, so we create a new one with updated metadata
        updated_metadata = {**raw_output.metadata, **audit_metadata}
        raw_output_with_audit = RawOutput(
            values=raw_output.values,
            method_name=raw_output.method_name,
            target_scalar_value=raw_output.target_scalar_value,
            metadata=updated_metadata
        )
        
        # 2. Derive CanonicalOutput via Projector
        canonical_output = CanonicalProjector.project(raw_output_with_audit, self.task_type)

        # 3. Capture costs — compute throughput from input shape
        # n_examples is always 1 for _execute_single (one sample per run).
        # n_tokens: for text use sequence length; for vision use H*W pixels.
        # When inputs is a list (multi-prompt DLBacktrace), skip token counting.
        n_tokens = None
        if isinstance(self.inputs, dict):
            try:
                if "input_ids" in self.inputs:
                    n_tokens = int(self.inputs["input_ids"].shape[-1])
                elif "pixel_values" in self.inputs:
                    pv = self.inputs["pixel_values"]
                    if pv.dim() == 4:  # [B, C, H, W]
                        n_tokens = int(pv.shape[-2] * pv.shape[-1])
            except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
                logger.debug("Skipping n_tokens for resource stats: %s", exc)

        resource_stats = monitor.get_stats(n_examples=1, n_tokens=n_tokens)

        return {
            "raw": raw_output_with_audit,
            "canonical": canonical_output,
            "resource_usage": resource_stats
        }
        
    def _execute_sequential(self) -> Dict[str, Union[RawOutput, CanonicalOutput]]:
        """Execute sequential attribution for multi-token generation."""
        # Prepare model for explanation
        if getattr(self.method, "requires_gradients", True):
            from interpsuite.adapters.model_adapter import ModelAdapter
            ModelAdapter.prepare_for_explanation(self.model, method=self.method)
        
        monitor = ResourceMonitor()
        
        with monitor:
            # Extract parameters
            max_new_tokens = self.generation_config.max_new_tokens
            input_ids = self.inputs["input_ids"].clone()  # [1, n_input]
            attention_mask = self.inputs.get("attention_mask")
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids)
            
            # Ensure inputs are on the same device as the model
            model_device = next(self.model.parameters()).device
            input_ids = input_ids.to(model_device)
            attention_mask = attention_mask.to(model_device)
            
            n_input = input_ids.shape[1]
            generated_tokens = []
            attribution_columns = []
            step_metadata = []
            
            # NEW: Collect layer-wise relevance for each step (if method supports it)
            sequential_layer_wise = []
            
            # Sequential generation and attribution loop
            for step in range(max_new_tokens):
                # 1. Build current context
                if step == 0:
                    current_input_ids = input_ids
                    current_attention_mask = attention_mask
                else:
                    # Append generated tokens to context
                    gen_tensor = torch.tensor(
                        generated_tokens, 
                        device=input_ids.device, 
                        dtype=input_ids.dtype
                    ).unsqueeze(0)
                    current_input_ids = torch.cat([input_ids, gen_tensor], dim=1)
                    
                    # Extend attention mask
                    gen_mask = torch.ones(
                        (1, len(generated_tokens)), 
                        device=attention_mask.device,
                        dtype=attention_mask.dtype
                    )
                    current_attention_mask = torch.cat([attention_mask, gen_mask], dim=1)
                
                current_inputs = {
                    "input_ids": current_input_ids,
                    "attention_mask": current_attention_mask
                }
                
                # 2. Generate next token (greedy decoding)
                with torch.no_grad():
                    outputs = self.model(**current_inputs)
                    logits = outputs.logits if hasattr(outputs, "logits") else outputs
                    next_token_logits = logits[0, -1, :]  # Last position
                    next_token_id = torch.argmax(next_token_logits).item()
                
                # 3. Compute attribution for this step
                # MaxLogitTarget automatically targets the predicted token
                step_raw_output = self.method.explain(
                    self.model, 
                    current_inputs, 
                    self.target_spec, 
                    task_type=self.task_type
                )
                
                # 4. Extract attribution for input tokens only
                step_attribution = step_raw_output.values  # Full context attribution
                
                if isinstance(step_attribution, torch.Tensor):
                    # A method that returns one vector per token ([1, seq_len, hidden], Saliency) is reduced to one
                    # score per token with the rule of the canonical projection and of GenerationAttributor: sum of
                    # absolute values for magnitude methods (metadata["abs"]), plain sum otherwise.
                    if step_attribution.ndim == 3 and step_attribution.shape[0] == 1:
                        is_magnitude = bool((step_raw_output.metadata or {}).get("abs"))
                        step_attribution = (step_attribution.abs() if is_magnitude else step_attribution).sum(dim=-1)
                    # Handle batch dimension - remove it if present
                    if step_attribution.ndim == 2 and step_attribution.shape[0] == 1:
                        # Remove batch dimension: [1, seq_len] -> [seq_len]
                        step_attribution = step_attribution.squeeze(0)
                    
                    if step_attribution.ndim == 1:
                        # Now we have [seq_len], extract first n_input elements
                        if step_attribution.shape[0] >= n_input:
                            input_attribution = step_attribution[:n_input]
                        else:
                            raise RuntimeError(
                                f"Step {step}: Attribution tensor too small. "
                                f"Expected at least {n_input} elements, got {step_attribution.shape[0]}"
                            )
                    else:
                        raise RuntimeError(
                            f"Step {step}: Unexpected attribution tensor shape: {step_attribution.shape}. "
                            f"Expected 1D or 2D with batch size 1."
                        )
                else:
                    raise RuntimeError(
                        f"Expected tensor attribution, got {type(step_attribution)}"
                    )
                
                attribution_columns.append(input_attribution)
                
                # NEW: Collect layer-wise relevance for this step
                # Store FULL CONTEXT (input + generated tokens) for accurate pruning/quantization
                if 'layer_wise_relevance' in step_raw_output.metadata:
                    try:
                        # Extract layer-wise data for FULL CONTEXT
                        layer_wise_rel = step_raw_output.metadata['layer_wise_relevance']
                        layer_wise_neuron = step_raw_output.metadata.get('layer_wise_neuron_relevance')
                        layer_wise_raw = step_raw_output.metadata.get('layer_wise_raw_relevance')
                        layer_info = step_raw_output.metadata.get('layer_conservation_info')
                        layer_type_map = step_raw_output.metadata.get('layer_type_map', {})
                        
                        # Store full context tensors (no slicing)
                        # IMPORTANT: Different tensors have different shapes:
                        # - layer_wise_relevance: [batch, seq_len] (contribution, summed over hidden_dim)
                        # - layer_wise_neuron_relevance: [batch, seq_len, hidden_dim] (full neuron detail for pruning)
                        # - layer_wise_raw_relevance: [batch, seq_len, hidden_dim] (raw gradients)
                        # seq_len grows with context: step 0 = n_input, step 1 = n_input+1, etc.
                        full_layer_wise_rel = {}
                        full_layer_wise_neuron = {}
                        full_layer_wise_raw = {}
                        full_layer_info = {}
                        
                        # Store contribution tensors (2D: [batch, seq_len])
                        for layer_name, layer_tensor in layer_wise_rel.items():
                            if isinstance(layer_tensor, torch.Tensor):
                                full_layer_wise_rel[layer_name] = layer_tensor.detach()
                            else:
                                full_layer_wise_rel[layer_name] = layer_tensor
                        
                        # Store neuron-level tensors (3D/4D: [batch, seq_len, hidden_dim] or [batch, channels, H, W])
                        if layer_wise_neuron:
                            for layer_name, layer_tensor in layer_wise_neuron.items():
                                if isinstance(layer_tensor, torch.Tensor):
                                    full_layer_wise_neuron[layer_name] = layer_tensor.detach()
                                else:
                                    full_layer_wise_neuron[layer_name] = layer_tensor
                        
                        # Store raw relevance tensors (3D: [batch, seq_len, hidden_dim])
                        if layer_wise_raw:
                            for layer_name, layer_tensor in layer_wise_raw.items():
                                if isinstance(layer_tensor, torch.Tensor):
                                    full_layer_wise_raw[layer_name] = layer_tensor.detach()
                                else:
                                    full_layer_wise_raw[layer_name] = layer_tensor
                        
                        # Store conservation info for full context
                        # Use the backend's computed values (already on full context)
                        if layer_info:
                            full_layer_info = layer_info
                        
                        sequential_layer_wise.append({
                            'step': step,
                            'token_id': next_token_id,
                            'token_text': self.tokenizer.decode([next_token_id]),
                            'layer_wise_relevance': full_layer_wise_rel,
                            'layer_wise_neuron_relevance': full_layer_wise_neuron if full_layer_wise_neuron else None,
                            'layer_wise_raw_relevance': full_layer_wise_raw if full_layer_wise_raw else None,
                            'layer_conservation_info': full_layer_info if full_layer_info else None,
                            'layer_type_map': layer_type_map,  # Store module types for counting
                            'input_token_count': n_input,  # NEW: Track input vs generated split
                            'generated_token_count': step,  # NEW: Number of generated tokens so far
                            'context_length': current_input_ids.shape[1],  # Total context length
                        })
                    except Exception as e:
                        # Log warning but don't crash the entire run
                        import warnings
                        warnings.warn(
                            f"Step {step}: Failed to collect layer-wise data: {str(e)}. "
                            f"Continuing without layer-wise data for this step (degraded mode).",
                            RuntimeWarning
                        )
                
                # 5. Store step metadata
                step_metadata.append({
                    "step": step,
                    "token_id": next_token_id,
                    "token_text": self.tokenizer.decode([next_token_id]),
                    "conservation_error": step_raw_output.metadata.get("conservation_error"),
                    "context_length": current_input_ids.shape[1],
                    "target_scalar_value": step_raw_output.target_scalar_value
                })
                
                # 6. Add token to generated sequence
                generated_tokens.append(next_token_id)
            
            # Stack attribution columns into matrix
            attribution_matrix = torch.stack(attribution_columns, dim=1)  # [n_input, max_new_tokens]
        
        # Package results
        values = {
            "attribution_matrix": attribution_matrix,
            "generated_tokens": generated_tokens,
            "input_ids": input_ids
        }
        
        metadata = {
            "method": self.method.name,
            "backend": getattr(self.method, 'backend', None),
            "sequential_attribution": True,
            "max_new_tokens": max_new_tokens,
            "step_metadata": step_metadata,
            "matrix_shape": list(attribution_matrix.shape),
            "generated_text": self.tokenizer.decode(generated_tokens),
            "task_type": self._normalize_task_name(self.task_type),
            "target_spec_type": type(self.target_spec).__name__,
            "target_semantics_applied": bool(getattr(self.method, "requires_target_spec", True)),  # False for attention
            "generation_config": self.generation_config,  # Store for stability analysis
            "sequential_layer_wise": sequential_layer_wise if sequential_layer_wise else None  # NEW
        }
        
        # Add layer counting metadata if layer-wise data is available
        if sequential_layer_wise and len(sequential_layer_wise) > 0:
            first_step = sequential_layer_wise[0]
            if 'layer_wise_relevance' in first_step and first_step['layer_wise_relevance']:
                layer_type_map = first_step.get('layer_type_map', {})

                # Count from canonical hook registry so IG/LRP report the same
                # architecture-level totals even if per-step gradients differ.
                if layer_type_map:
                    linear_count = sum(
                        1 for type_name in layer_type_map.values()
                        if type_name in ['Linear', 'Conv1d', 'Conv1D', 'Conv2d', 'Conv3d', 'Embedding']
                    )
                    all_layers_count = len(layer_type_map)
                else:
                    # Backward-compatible fallback for older metadata
                    layer_names = list(first_step['layer_wise_relevance'].keys())
                    linear_count = sum(
                        1 for name in layer_names
                        if layer_type_map.get(name, '') in ['Linear', 'Conv1d', 'Conv1D', 'Conv2d', 'Conv3d', 'Embedding']
                    )
                    all_layers_count = len(layer_names)
                
                metadata['linear_layers'] = linear_count
                metadata['all_layers'] = all_layers_count
                metadata['layer_type_map'] = layer_type_map  # Store for display formatting

        raw_output = RawOutput(
            values=values,
            method_name=self.method.name,
            target_scalar_value=None,
            metadata=metadata
        )

        canonical_output = CanonicalProjector.project(raw_output, self.task_type)

        resource_stats = monitor.get_stats()

        return {
            "raw": raw_output,
            "canonical": canonical_output,
            "resource_usage": resource_stats
        }