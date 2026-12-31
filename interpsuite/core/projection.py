import torch
from typing import Dict, Any, Optional, Union, List
from interpsuite.core.output import RawOutput, CanonicalOutput
from interpsuite.core.modality import normalize_task_name as _normalize_task_name, get_modality_for_task

class CanonicalProjector:
    """
    Standardizes the projection of RawOutput into CanonicalOutput.
    
    Ensures that different methods (gradient-based, relevance-based) 
    are projected into the same evaluation space while recording the transformation.
    """
    
    @staticmethod
    def _normalize_task_name(task_type: str) -> str:
        """Normalize task name to canonical form (single source: modality registry)."""
        return _normalize_task_name(task_type)
    
    @staticmethod
    def project(raw_output: RawOutput, task_type: str) -> CanonicalOutput:
        """
        Projects raw attribution to canonical form.
        
        Rules:
        - Text (Batch, Seq, Dim): -> (Seq) via sum/abs sum
        - Image (Batch, Channels, H, W) OR (Batch, H, W, Channels): -> (H, W) via sum/abs sum over channels
        
        DLBacktrace Constraint:
        - For DLBacktrace, relevance MUST be token-level (input_ids).
        - No fallbacks, no guessing, no aggregation.
        - Fail loudly if input_ids relevance is missing.
        
        Sequential Attribution:
        - For sequential attribution, pass through attribution matrix unchanged.
        - Validate matrix structure and dimensions.
        """
        # Normalize task name to canonical form (with hyphens)
        task_type = CanonicalProjector._normalize_task_name(task_type)
        method_name = raw_output.method_name.lower()
        raw_values = raw_output.values
        
        # Check for sequential attribution first
        is_sequential = raw_output.metadata.get("sequential_attribution", False)
        
        if is_sequential:
            return CanonicalProjector._project_sequential_attribution(raw_output, task_type)
        
        is_gradient = any(kw in method_name for kw in ["grad", "saliency", "integrated", "shap"])
        is_relevance = any(kw in method_name for kw in ["lrp", "dlbacktrace", "relevance"])
        is_dlbacktrace = "dlbacktrace" in method_name
        
        provenance = {
            "original_method": raw_output.method_name,
            "task_type": task_type,
            "raw_shape": list(raw_values.shape) if hasattr(raw_values, "shape") else None
        }

        feature_space = "token"

        # CanonicalProjector DLBacktrace-specific hard rules
        # Add first-class DLBacktrace branch with no fallbacks
        # Do NOT aggregate channels, sum, or take abs - preserve semantics.
        if is_dlbacktrace:
            # Extract task from metadata
            dl_task = raw_output.metadata.get("dl_task")
            if dl_task is None:
                raise RuntimeError(
                    "DLBacktrace metadata must contain 'dl_task' key. "
                    "This should be set by DLBacktraceMethod.explain()."
                )
            
            # Task-specific validation and extraction
            # Separate text-classification and generation (they have different semantics)
            if dl_task == "text-classification":
                if not isinstance(raw_values, dict) or "input_ids" not in raw_values:
                    raise RuntimeError(
                        "DLBacktrace text-classification requires token-level relevance "
                        "under 'input_ids' key in RawOutput.values"
                    )
                vals = raw_values["input_ids"]  # (B, T, D) or (B, T)
                
                # Handle batch dimension (v1: batch size must be 1)
                if vals.ndim >= 2 and vals.shape[0] != 1:
                    raise RuntimeError(
                        f"DLBacktrace v1 requires batch size 1, got {vals.shape[0]}"
                    )
                
                # Remove batch dimension if present
                if vals.ndim >= 2 and vals.shape[0] == 1:
                    canonical_values = vals[0]  # (T, D) or (T,)
                else:
                    canonical_values = vals
                
                # Enforce CanonicalOutput contract: one value per feature
                # Text CanonicalOutput must be (T,), not (T, D)
                if canonical_values.ndim == 2:
                    canonical_values = canonical_values.sum(dim=-1)
                    provenance.setdefault("projection_rule", "sum_embedding_dim")
                else:
                    provenance.setdefault("projection_rule", "identity_token_level")
                
                feature_space = "token"
                provenance["embedding_semantics"] = "preserved"
            
            elif dl_task == "generation":
                # DLBacktrace generation
                # For multi-token (sequential_attribution=True), this is handled by _project_sequential_attribution
                # This path is only for single-token generation
                if not isinstance(raw_values, dict) or "relevance_trace" not in raw_values:
                    raise RuntimeError(
                        "DLBacktrace generation requires 'relevance_trace' in RawOutput.values"
                    )
                
                relevance_trace = raw_values["relevance_trace"]
                
                # Validate it's a list
                if not isinstance(relevance_trace, list) or len(relevance_trace) == 0:
                    raise RuntimeError(
                        f"DLBacktrace generation relevance_trace must be a non-empty list, "
                        f"got type: {type(relevance_trace)}"
                    )
                
                # Single generated token: one score per input token, like every other method. The full
                # trace (every graph node) stays in raw.values["relevance_trace"].
                step = relevance_trace[0]
                if not isinstance(step, dict) or "input_ids" not in step:
                    raise RuntimeError(
                        "DLBacktrace generation step has no token-level relevance under 'input_ids'"
                    )
                vals = torch.as_tensor(step["input_ids"]).detach()
                if vals.ndim >= 2 and vals.shape[0] != 1:
                    raise RuntimeError(f"DLBacktrace v1 requires batch size 1, got {vals.shape[0]}")
                if vals.ndim >= 2:
                    vals = vals[0]  # (T,) or (T, D)
                if vals.ndim == 2:
                    vals = vals.sum(dim=-1)
                    provenance.setdefault("projection_rule", "first_step_input_ids_sum_embedding_dim")
                else:
                    provenance.setdefault("projection_rule", "first_step_input_ids")
                if vals.ndim != 1:
                    raise RuntimeError(
                        f"DLBacktrace generation token relevance must reduce to 1D (T,), got {tuple(vals.shape)}"
                    )
                canonical_values = vals
                provenance["generation_steps"] = len(relevance_trace)
                provenance["value_structure"] = "token_scores"
                provenance["full_trace"] = "raw.values['relevance_trace']"

                feature_space = "token"
                
            elif dl_task == "image-classification":
                if not isinstance(raw_values, dict) or "pixel_values" not in raw_values:
                    raise RuntimeError(
                        "DLBacktrace image-classification requires pixel-level relevance "
                        "under 'pixel_values' key in RawOutput.values"
                    )
                vals = raw_values["pixel_values"]  # (B, C, H, W)
                
                # Handle batch dimension (v1: batch size must be 1)
                if vals.ndim >= 3 and vals.shape[0] != 1:
                    raise RuntimeError(
                        f"DLBacktrace v1 requires batch size 1, got {vals.shape[0]}"
                    )
                
                # Remove batch dimension if present
                if vals.ndim >= 3 and vals.shape[0] == 1:
                    canonical_values = vals[0]  # (C, H, W)
                else:
                    canonical_values = vals
                
                feature_space = "pixel"
                provenance["channel_semantics"] = "preserved"
                
            else:
                raise ValueError(f"Unknown DLBacktrace task: {dl_task}")
            
            # Validate shape after batch removal (skip for generation which uses list structure)
            if dl_task != "generation":
                if feature_space == "token":
                    if canonical_values.ndim not in [1, 2]:
                        raise RuntimeError(
                            f"DLBacktrace token-level relevance must be 1D (T,) or 2D (T, D), "
                            f"got shape: {canonical_values.shape}"
                        )
                elif feature_space == "pixel":
                    if canonical_values.ndim != 3:
                        raise RuntimeError(
                            f"DLBacktrace pixel-level relevance must be 3D (C, H, W), "
                            f"got shape: {canonical_values.shape}"
                        )
            
            # Record audit signals
            provenance.setdefault("projection_rule", "dlbacktrace_task_specific_identity")
            provenance["scalar_semantics_applied"] = False
            provenance["dl_task"] = dl_task
            
            return CanonicalOutput(
                values=canonical_values,
                feature_space=feature_space,
                provenance=provenance
            )

        if isinstance(raw_values, torch.Tensor):
            # Clean up batch dim if size 1
            if raw_values.shape[0] == 1:
                vals = raw_values.squeeze(0)
            else:
                # TODO: Handle batch > 1 explicitly via mapping? For now assume batch 1 processing
                vals = raw_values[0]

            # Dispatch by modality (supports any registered modality)
            modality = get_modality_for_task(task_type)
            if modality is not None:
                feature_space = modality.feature_space
            else:
                feature_space = "token"

            if feature_space == "pixel":
                # Expected Raw shapes for Image usually: (C, H, W) or (H, W, C)
                # We want (H, W) map
                
                # Heuristic: Find the channel dimension (usually size 3 or 1)
                # If 3D tensor
                if vals.ndim == 3:
                    # Check if channel is first or last
                    # Typically (C, H, W) -> min dim is often C
                    dims = list(vals.shape)
                    c_dim = dims.index(min(dims)) 
                    
                    if is_gradient:
                        # Gradients: Magnitude (L2 or L1) over channels? Spec says "scalar attribution per feature"
                        # Standard practice: sum or mean over channels, then abs? Or abs then sum?
                        # Captum usually does L2 norm over channels. Spec says "Project RawOutput... into one attribution score per user feature"
                        # For pixels, the feature is the pixel (x,y).
                        # Let's use Sum of Abs for robustness unless specified otherwise
                        canonical_values = vals.abs().sum(dim=c_dim)
                        provenance.setdefault("projection_rule", f"abs_sum_dim_{c_dim}")
                    else:
                        # Relevance: Conservation implies Sum
                        canonical_values = vals.sum(dim=c_dim)
                        provenance.setdefault("projection_rule", f"sum_dim_{c_dim}")

                elif vals.ndim == 2:
                    # Already 2D (grayscale or pre-aggregated)
                    canonical_values = vals
                    provenance.setdefault("projection_rule", "identity_2d")
                else: 
                     # Fallback
                    canonical_values = vals

            else:
                # Token or other sequence-like modality: (Seq, EmbedDim) -> (Seq,)
                if vals.ndim == 2:
                    if is_gradient:
                        canonical_values = vals.abs().sum(dim=-1)
                        provenance.setdefault("projection_rule", "abs_sum_last_dim")
                    else:
                        canonical_values = vals.sum(dim=-1)
                        provenance.setdefault("projection_rule", "sum_last_dim")
                elif vals.ndim == 1:
                    canonical_values = vals
                    provenance.setdefault("projection_rule", "identity_1d")
                else:
                    canonical_values = vals # Fallback
            
            final_values = canonical_values
            signed_view, magnitude_view = CanonicalProjector._both_views(
                vals, feature_space, raw_output, provenance)

        else:
            final_values = torch.tensor([])
            provenance.setdefault("projection_rule", "custom_unsupported")
            signed_view = magnitude_view = None

        return CanonicalOutput(
            values=final_values,
            feature_space=feature_space,
            provenance=provenance,
            signed_values=signed_view,
            magnitude_values=magnitude_view,
        )

    # Methods whose raw output is not a contribution, so its sign carries no "for / against" meaning.
    _UNSIGNED = {
        "saliency": "Saliency is a sensitivity (|gradient|), not a contribution: it has no 'for or against' sign",
        "attention": "attention weights are never negative: there is no sign",
    }

    @staticmethod
    def _both_views(vals: torch.Tensor, feature_space: str, raw_output: RawOutput, provenance: Dict[str, Any]):
        """
        Signed and magnitude views of a (batch-free) token or pixel attribution, and their provenance labels.
        The reduction mirrors the default one (channel dim for images, embedding dim for (T, D) text):
          signed    = sum over that dim            (1D / 2D-image outputs: as returned)
          magnitude = sum of |.| over that dim     (1D / 2D-image outputs: |.|)
        """
        name = raw_output.method_name.lower()
        reason = next((r for kw, r in CanonicalProjector._UNSIGNED.items() if kw in name), None)
        if reason is None and raw_output.metadata.get("abs") is True:
            reason = f"{raw_output.method_name} declares its scores as magnitudes (metadata abs=True)"

        dim = None
        if feature_space == "pixel" and vals.ndim == 3:
            dims = list(vals.shape)
            dim = dims.index(min(dims))                  # same channel heuristic as the default view
        elif feature_space != "pixel" and vals.ndim == 2:
            dim = -1
        if dim is None:
            signed, magnitude = vals, vals.abs()
            rules = ("as_returned", "abs")
        else:
            signed, magnitude = vals.sum(dim=dim), vals.abs().sum(dim=dim)
            rules = (f"sum_dim_{dim}", f"abs_sum_dim_{dim}")

        rule = str(provenance.get("projection_rule", ""))
        if rule.startswith("abs"):
            default_view = "magnitude"
        elif reason is None:
            default_view = "signed"
        else:
            default_view = "magnitude" if bool((vals >= 0).all()) else "as_returned"
        provenance["default_view"] = default_view
        provenance["default_view_rule"] = ("method-name keyword (grad / saliency / integrated / shap -> |.| when "
                                           "channels or embedding dims are summed)")
        provenance["signed_view_rule"] = None if reason else rules[0]
        provenance["magnitude_view_rule"] = rules[1]
        provenance["signed_available"] = reason is None
        if reason:
            provenance["signed_unavailable_reason"] = reason
        if dim is None and vals.ndim == 1 and feature_space != "pixel":
            provenance["magnitude_note"] = ("token scores were already summed over the embedding by the method, so "
                                            "the magnitude view is |sum|, not sum of |.|")
        return (None if reason else signed), magnitude
    
    @staticmethod
    def _project_sequential_attribution(raw_output: RawOutput, task_type: str) -> CanonicalOutput:
        """Project sequential attribution to canonical form."""
        
        if not isinstance(raw_output.values, dict):
            raise RuntimeError("Sequential attribution requires dict values")
        
        # Check if this is DLBacktrace format (has relevance_trace) or LRP/IG format (has attribution_matrix)
        if "relevance_trace" in raw_output.values:
            # DLBacktrace format: convert to matrix
            relevance_trace = raw_output.values["relevance_trace"]
            
            if not isinstance(relevance_trace, list) or len(relevance_trace) == 0:
                raise RuntimeError(
                    f"DLBacktrace relevance_trace must be a non-empty list, got {type(relevance_trace)}"
                )
            
            # Extract input_ids relevance from each step
            step_relevances = []
            for step_dict in relevance_trace:
                if 'input_ids' not in step_dict:
                    raise RuntimeError("DLBacktrace generation step missing 'input_ids' key")
                step_rel = step_dict['input_ids']
                if step_rel.dim() == 2:  # [batch, seq_len]
                    step_rel = step_rel.squeeze(0)  # Remove batch dim
                step_relevances.append(step_rel)
            
            # Find minimum length (input length from first step)
            min_len = step_relevances[0].shape[0]
            
            # Stack into matrix [n_input, n_generated]
            attribution_matrix = torch.stack([s[:min_len] for s in step_relevances], dim=1)
            
            # Create step_metadata from DLBacktrace metadata
            step_metadata = []
            generated_ids = raw_output.metadata.get("generated_ids", None)
            
            if generated_ids is None:
                raise RuntimeError(
                    "DLBacktrace metadata missing 'generated_ids'. "
                    "This is required to create step_metadata for evaluation."
                )
            
            # Handle both 2D (batch, seq) and 1D (seq) formats
            if isinstance(generated_ids, torch.Tensor):
                if generated_ids.ndim == 2:
                    generated_ids = generated_ids[0]  # [batch, seq] -> [seq]
                generated_ids = generated_ids.tolist()  # Convert to list
            elif isinstance(generated_ids, list):
                if len(generated_ids) > 0 and isinstance(generated_ids[0], list):
                    generated_ids = generated_ids[0]  # [[...]] -> [...]
            else:
                raise RuntimeError(
                    f"Invalid generated_ids type: {type(generated_ids)}. "
                    f"Expected tensor or list."
                )
            
            # CRITICAL: DLBacktrace relevance vectors have length = input_length
            # because they only compute relevance for input tokens at each step
            input_length = min_len
            
            # Validate: generated_ids should be input + generated tokens
            if len(generated_ids) < input_length:
                raise RuntimeError(
                    f"Invalid generated_ids: length {len(generated_ids)} < input_length {input_length}. "
                    f"Expected generated_ids to contain input + generated tokens."
                )
            
            # Extract only the newly generated tokens (after input)
            new_tokens = generated_ids[input_length:]
            
            # Validate: number of new tokens should match number of relevance steps
            if len(new_tokens) != len(relevance_trace):
                raise RuntimeError(
                    f"Mismatch: {len(new_tokens)} new tokens but {len(relevance_trace)} relevance steps. "
                    f"generated_ids length: {len(generated_ids)}, input_length: {input_length}"
                )
            
            for step_idx in range(len(relevance_trace)):
                token_id = new_tokens[step_idx]
                step_metadata.append({
                    "step": step_idx,
                    "token_id": int(token_id),  # Ensure it's a Python int, not tensor
                    "token_text": "",  # Will be filled by evaluation if tokenizer available
                    "target_scalar_value": None,  # DLBacktrace doesn't have scalar targets
                    "context_length": input_length + step_idx,  # Context grows with each step
                    "conservation_error": None
                })
            
            # Store step_metadata in raw_output.metadata for evaluation
            # NOTE: This mutates raw_output, but it's necessary because:
            # 1. DLBacktrace doesn't create step_metadata (not its responsibility)
            # 2. Projection layer creates it from DLBacktrace's generated_ids
            # 3. Evaluation layer needs it from raw.metadata
            # This is safe because projection happens before evaluation.
            # CRITICAL: raw_output is frozen dataclass, but metadata dict is mutable
            raw_output.metadata["step_metadata"] = step_metadata
            
            # Also store in provenance as backup
            step_metadata_for_provenance = step_metadata
            
        elif "attribution_matrix" in raw_output.values:
            # LRP/IG format
            attribution_matrix = raw_output.values["attribution_matrix"]
            step_metadata_for_provenance = raw_output.metadata.get("step_metadata")
        else:
            raise RuntimeError(
                "Sequential attribution requires either 'attribution_matrix' (LRP/IG) or 'relevance_trace' (DLBacktrace) key"
            )
        
        # Validate shape
        if not isinstance(attribution_matrix, torch.Tensor):
            raise RuntimeError(
                f"Attribution matrix must be a tensor, got {type(attribution_matrix)}"
            )
        
        if attribution_matrix.ndim != 2:
            raise RuntimeError(
                f"Attribution matrix must be 2D, got shape: {attribution_matrix.shape}"
            )
        
        n_input, n_generated = attribution_matrix.shape
        expected_generated = raw_output.metadata.get("max_new_tokens")
        
        if expected_generated and n_generated != expected_generated:
            raise RuntimeError(
                f"Matrix columns ({n_generated}) don't match max_new_tokens ({expected_generated})"
            )
        
        provenance = {
            "original_method": raw_output.method_name,
            "task_type": task_type,
            "projection_rule": "identity_sequential_matrix",
            "matrix_shape": list(attribution_matrix.shape),
            "num_input_tokens": n_input,
            "num_generated_tokens": n_generated,
            "sequential_attribution": True,
            "raw_shape": None,  # Matrix doesn't have single shape concept
            "step_metadata": step_metadata_for_provenance if "relevance_trace" in raw_output.values else None
        }
        
        return CanonicalOutput(
            values=attribution_matrix,
            feature_space="token",
            provenance=provenance
        )