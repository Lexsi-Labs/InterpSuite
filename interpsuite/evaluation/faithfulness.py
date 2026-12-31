"""
Faithfulness evaluation metrics for attributions.

Provides deletion and insertion curves to measure how well
attributions identify tokens that are important for predictions.
"""

from typing import Dict, Any, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from scipy.integrate import trapezoid

# Top-k fractions for comprehensiveness / sufficiency (ERASER benchmark, DeYoung et al., ACL 2020).
ERASER_BINS = (0.01, 0.05, 0.10, 0.20, 0.50)


def _n_top(fraction: float, total: int) -> int:
    """Number of features in the top `fraction` (at least 1, so short sentences are still measured)."""
    return min(total, max(1, int(np.ceil(fraction * total))))


RANKINGS = ("abs", "signed")


def _rank_features(relevance, is_vision: bool, batch_idx: int, ranking: str):
    """
    Per-feature scores (flattened) and their order, most relevant first.

    ranking="abs"    by magnitude: the library's original behaviour. A feature that argues AGAINST the prediction
                     ranks as high as one that supports it.
    ranking="signed" by signed score, most supporting first. Meaningful for signed methods (Grad x Input, IG, LRP);
                     for Saliency (always >= 0) both rankings are the same.
    """
    if ranking not in RANKINGS:
        raise ValueError(f"ranking must be one of {RANKINGS}; got {ranking!r}")
    mag = np.abs if ranking == "abs" else (lambda x: x)
    if isinstance(relevance, torch.Tensor):
        # Convert bfloat16 to float32 for numpy compatibility
        if relevance.dtype == torch.bfloat16:
            relevance = relevance.float()
        relevance = relevance.detach().cpu().numpy()
    if relevance.ndim == 1:
        token_relevance = relevance
    elif relevance.ndim == 2:
        token_relevance = relevance[batch_idx] if not is_vision else relevance  # vision: a 2D (H, W) map
    elif is_vision:
        if relevance.ndim != 3:
            raise RuntimeError("Vision faithfulness expects relevance of shape (H, W) or (C, H, W)")
        token_relevance = mag(relevance).sum(axis=0)                # (C, H, W) -> (H, W)
    else:
        token_relevance = mag(relevance[batch_idx]).sum(axis=-1)    # text (B, T, D) -> (T,)
    flat_relevance = mag(token_relevance).flatten()
    # .copy() removes the negative stride (PyTorch indexing does not accept it)
    sorted_indices = np.argsort(flat_relevance)[::-1].copy()
    return flat_relevance, sorted_indices


class FaithfulnessMetrics:
    """
    Faithfulness metrics for attributions.
    
    Faithfulness measures how well the attribution identifies
    tokens that actually matter for the model's prediction.
    
    Key metrics:
    - Deletion curve: Remove important tokens, confidence should drop
    - Insertion curve: Add important tokens, confidence should rise
    - comprehensiveness_topk: mean confidence drop after removing only the top 1/5/10/20/50% features
      (ERASER, DeYoung et al. 2020; higher = better)
    - sufficiency_topk: mean confidence lost when keeping only the top 1/5/10/20/50% features
      (ERASER; lower = better)
    Both accept ranking="abs" (by |score|, default) or ranking="signed" (most supporting first).

    The keys "comprehensiveness" and "sufficiency" keep their original meaning (drop after deleting 100% of the
    features; confidence with 100% inserted). Both are the same for every attribution method, so they cannot
    compare methods; they are kept so that saved results and thresholds do not silently change meaning.
    Use the *_topk keys to compare methods.
    
    Example:
        >>> result = FaithfulnessMetrics.deletion_curve(
        ...     model, inputs, relevance, tokenizer=tokenizer
        ... )
        >>> print(f"AUC: {result['auc']:.3f}")
    """
    
    @staticmethod
    def deletion_curve(
        model: nn.Module,
        inputs: Dict[str, torch.Tensor],
        relevance: Union[np.ndarray, torch.Tensor],
        steps: int = 10,
        batch_idx: int = 0,
        baseline_val: float = 0.0,
        tokenizer: Optional[Any] = None, # For text checking
        seed: Optional[int] = None,  # For deterministic behavior
        bins: tuple = ERASER_BINS,   # top-k fractions for comprehensiveness
        ranking: str = "abs",        # "abs" (by magnitude, default) or "signed" (most supporting first)
    ) -> Dict[str, Any]:
        """
        Deletion curve: progressively remove most relevant tokens.
        
        Process:
        1. Get original prediction confidence for predicted class
        2. Sort tokens by relevance (most important first)
        3. For each step, delete top-k% tokens (replace with PAD)
        4. Measure confidence drop
        5. Compute AUC (lower = better faithfulness)
        
        Args:
            model: PyTorch model
            inputs: Model inputs: `input_ids` (batch, seq_len) and `attention_mask` for text, or `pixel_values`
            tokenizer: HuggingFace tokenizer with pad_token_id
            relevance: Token relevance scores (batch, seq_len) or (seq_len,)
            steps: Number of deletion steps
            batch_idx: Which batch element to evaluate
            seed: Random seed for deterministic behavior
            bins: top-k fractions averaged into comprehensiveness (default ERASER 1/5/10/20/50%)
            ranking: "abs" ranks features by |relevance| (original behaviour); "signed" ranks the most
                SUPPORTING features first, so features that argue against the prediction are deleted last
            
        Returns:
            Dictionary with:
                - deletion_fractions: List of deletion percentages
                - confidences: List of prediction confidences
                - auc: Area under curve (lower = better)
                - final_confidence: Confidence after full deletion
                - comprehensiveness_topk: mean confidence drop after removing only the top-k% features,
                  k in `bins` (ERASER; higher = better)
                - comprehensiveness_topk_bins: the drop for each k
                - comprehensiveness: (original meaning) drop after removing 100% of the features. The same
                  for every attribution method, so it cannot compare methods; use comprehensiveness_topk.
                - interpretation: Human-readable interpretation
        """
        # Ensure deterministic behavior
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
        # Reject generation tasks explicitly — check input keys, not raw output keys
        if "generated_ids" in inputs or (
            "input_ids" not in inputs and "pixel_values" not in inputs
        ):
            raise RuntimeError(
                "FaithfulnessMetrics does not support generation tasks. "
                "Use faithfulness only for text- or image-classification."
            )
        
        # DETECT MODALITY
        is_vision = "pixel_values" in inputs
        device = next(model.parameters()).device # reliable device check
        
        # Prepare inputs based on modality
        if is_vision:
            input_tensor = inputs["pixel_values"]
            # Shape: (Batch, C, H, W)
            # Relevance: (H, W) or (Batch, H, W)
            # Flatten to (N, H*W) for sorting
            # We assume relevance is 2D (H, W) for this batch or 3D
            pass # Handling below
        else:
            input_tensor = inputs.get("input_ids")
            if input_tensor is None:
                 raise ValueError("Faithfulness expects 'input_ids' or 'pixel_values'.")
        
        # Relevance for this batch element, ranked most relevant first ("abs" or "signed", see _rank_features)
        flat_relevance, sorted_indices = _rank_features(relevance, is_vision, batch_idx, ranking)

        # Get original prediction
        model.eval()
        with torch.no_grad():
            # For vision models, pass pixel_values as positional arg
            if is_vision:
                outputs = model(inputs["pixel_values"])
            else:
                outputs = model(**inputs)
            if hasattr(outputs, "logits"):
                logits = outputs.logits
            else:
                logits = outputs
            
            probs = torch.softmax(logits, dim=-1)
            original_pred_class = logits[batch_idx].argmax(dim=-1).item()
            original_conf = probs[batch_idx, original_pred_class].item()
            
        confidences = [original_conf]
        deletion_fractions = [0.0]
        
        total_features = flat_relevance.size

        def _conf_after_deleting(num_to_delete):
            # Create modified input
            perturbed_inputs = {k: v.clone() if isinstance(v, torch.Tensor) else v for k,v in inputs.items()}
            
            if is_vision:
                # Zero out top pixels. 
                # input_tensor is (Batch, C, H, W). We modify the clone.
                # indices are into flattened (H*W)
                pix_vals = perturbed_inputs["pixel_values"] # (B, C, H, W)
                c = pix_vals.shape[1]
                h = pix_vals.shape[2]
                w = pix_vals.shape[3]
                
                # We need to map linear idx back to (h, w)
                curr_indices = sorted_indices[:num_to_delete]
                
                # Create mask
                mask = np.ones(total_features, dtype=bool)
                mask[curr_indices] = False
                mask = mask.reshape(h, w)
                mask_t = torch.tensor(mask, device=device).unsqueeze(0).unsqueeze(0) # (1, 1, H, W)
                
                # Apply mask (broadcast over C)
                perturbed_inputs["pixel_values"] = pix_vals * mask_t
                
            else:
                # Text: Mask tokens with PAD
                # indices are into (SeqLen)
                inp_ids = perturbed_inputs["input_ids"]
                pad_id = 0 if tokenizer is None else getattr(tokenizer, "pad_token_id", 0)
                if pad_id is None: pad_id = 0
                
                curr_indices = sorted_indices[:num_to_delete]
                inp_ids[batch_idx, curr_indices] = pad_id
                # Update attention mask too if present
                if "attention_mask" in perturbed_inputs:
                     perturbed_inputs["attention_mask"][batch_idx, curr_indices] = 0
            
            # Predict
            with torch.no_grad():
                if is_vision:
                    out = model(perturbed_inputs["pixel_values"])
                else:
                    out = model(**perturbed_inputs)
                raw = out.logits if hasattr(out, "logits") else out
                p = torch.softmax(raw, dim=-1)
                return p[batch_idx, original_pred_class].item()

        for step in range(1, steps + 1):
            frac = step / steps
            confidences.append(_conf_after_deleting(int(frac * total_features)))
            deletion_fractions.append(frac)

        # Compute AUC (lower = better)
        auc = float(trapezoid(confidences, deletion_fractions))

        # Comprehensiveness, ERASER definition (DeYoung et al., 2020): mean confidence drop after removing ONLY the
        # top-k% most relevant features, k in `bins` (higher = better). Returned as "comprehensiveness_topk".
        # "comprehensiveness" keeps its original meaning (the drop after removing 100% of the features), which
        # cannot depend on the attribution: every method gives the same number.
        bin_drops = {k: original_conf - _conf_after_deleting(_n_top(k, total_features)) for k in bins}
        comprehensiveness_topk = float(np.mean(list(bin_drops.values())))

        return {
            "deletion_fractions": deletion_fractions,
            "confidences": confidences,
            "auc": auc,
            "final_confidence": confidences[-1],
            "comprehensiveness_topk": comprehensiveness_topk,
            "comprehensiveness_topk_bins": bin_drops,
            "comprehensiveness": float(original_conf - confidences[-1]),
            "original_confidence": original_conf,
            "ranking": ranking,
            "interpretation": (
                f"AUC={auc:.3f} (lower=better). Removing only the top {', '.join(f'{k:.0%}' for k in bins)} "
                f"most relevant features lowered confidence by {comprehensiveness_topk:.1%} on average (higher=better)."
            ),
        }
    
    @staticmethod
    def insertion_curve(
        model: nn.Module,
        inputs: Dict[str, torch.Tensor],
        relevance: Union[np.ndarray, torch.Tensor],
        steps: int = 10,
        batch_idx: int = 0,
        baseline_val: Optional[Union[float, torch.Tensor]] = None,
        tokenizer: Optional[Any] = None,
        seed: Optional[int] = None,  # For deterministic behavior
        bins: tuple = ERASER_BINS,   # top-k fractions for sufficiency
        ranking: str = "abs",        # "abs" (by magnitude, default) or "signed" (most supporting first)
    ) -> Dict[str, Any]:
        """
        Insertion curve: progressively add most relevant tokens.
        
        Process:
        1. Start with all PAD tokens (baseline)
        2. Sort tokens by relevance (most important first)
        3. For each step, insert top-k% tokens
        4. Measure confidence increase
        5. Compute AUC (higher = better faithfulness)
        
        Args:
            model: PyTorch model
            inputs: Model inputs: `input_ids` and `attention_mask` for text, or `pixel_values`
            tokenizer: HuggingFace tokenizer
            relevance: Token relevance scores
            steps: Number of insertion steps
            batch_idx: Which batch element to evaluate
            seed: Random seed for deterministic behavior
            bins: top-k fractions averaged into sufficiency (default ERASER 1/5/10/20/50%)
            ranking: "abs" ranks features by |relevance| (original behaviour); "signed" ranks the most
                SUPPORTING features first
            
        Returns:
            Dictionary with insertion curve results, including
                - sufficiency_topk: mean confidence LOST when keeping only the top-k% features, k in `bins`
                  (ERASER; lower = better)
                - sufficiency_topk_bins: the loss for each k
                - sufficiency: (original meaning) confidence with 100% inserted. This is just the original
                  input again, the same for every attribution method; use sufficiency_topk.
        """
        # Ensure deterministic behavior
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
        # Reject generation tasks explicitly — check input keys, not raw output keys
        if "generated_ids" in inputs or (
            "input_ids" not in inputs and "pixel_values" not in inputs
        ):
            raise RuntimeError(
                "FaithfulnessMetrics does not support generation tasks. "
                "Use faithfulness only for text- or image-classification."
            )
        
        # DETECT MODALITY
        is_vision = "pixel_values" in inputs
        device = next(model.parameters()).device
        
        # Prepare inputs based on modality
        if is_vision:
            input_tensor = inputs["pixel_values"]
        else:
            input_tensor = inputs.get("input_ids")
            if input_tensor is None:
                 raise ValueError("Faithfulness expects 'input_ids' or 'pixel_values'.")
        
        # Relevance, ranked most relevant first ("abs" or "signed", see _rank_features)
        flat_relevance, sorted_indices = _rank_features(relevance, is_vision, batch_idx, ranking)

        # Get original prediction (Target Class)
        model.eval()
        with torch.no_grad():
            if is_vision:
                outputs = model(inputs["pixel_values"])
            else:
                outputs = model(**inputs)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs
            original_pred_class = logits[batch_idx].argmax(dim=-1).item()
            original_conf = torch.softmax(logits, dim=-1)[batch_idx, original_pred_class].item()

        total_features = flat_relevance.size
        
        # Start with Baseline
        baseline_inputs = {k: v.clone() if isinstance(v, torch.Tensor) else v for k,v in inputs.items()}
        
        if is_vision:
            # Baseline for vision: Use ImageNet mean (proper baseline for pretrained models)
            # ImageNet normalization: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            # But images are already normalized, so we need the normalized mean value
            # Normalized mean = (mean - mean) / std = 0
            # So we use 0 as baseline, which represents the mean in normalized space
            if baseline_val is None:
                baseline_val = 0.0  # Mean in normalized ImageNet space
            
            if isinstance(baseline_val, (int, float)):
                b_pix = torch.full_like(baseline_inputs["pixel_values"], baseline_val)
            else:
                b_pix = baseline_val.to(device)
            baseline_inputs["pixel_values"] = b_pix
        else:
            # Baseline is PAD
            if baseline_val is None:
                baseline_val = 0.0
            pad_id = 0 if tokenizer is None else getattr(tokenizer, "pad_token_id", 0)
            if pad_id is None: pad_id = 0
            baseline_inputs["input_ids"][batch_idx, :] = pad_id
            if "attention_mask" in baseline_inputs:
                baseline_inputs["attention_mask"][batch_idx, :] = 0
        
        # Get baseline confidence
        with torch.no_grad():
            if is_vision:
                b_out = model(baseline_inputs["pixel_values"])
            else:
                b_out = model(**baseline_inputs)
            b_logits = b_out.logits if hasattr(b_out, "logits") else b_out
            b_probs = torch.softmax(b_logits, dim=-1)
            baseline_conf = b_probs[batch_idx, original_pred_class].item()
            
        confidences = [baseline_conf]
        insertion_fractions = [0.0]
        
        def _conf_with_only(num_to_insert):
            # Start from baseline
            # Actually we can just build up cumulatively but let's re-construct to be safe/stateless
            current_inputs = {k: v.clone() if isinstance(v, torch.Tensor) else v for k,v in baseline_inputs.items()}
            
            curr_indices = sorted_indices[:num_to_insert]
            
            if is_vision:
                 # Restore pixels from original
                 orig_pix = inputs["pixel_values"] # (B, C, H, W)
                 curr_pix = current_inputs["pixel_values"]
                 h = orig_pix.shape[2]
                 w = orig_pix.shape[3]
                 
                 # Mask of pixels to Restore
                 mask = np.zeros(total_features, dtype=bool)
                 mask[curr_indices] = True
                 mask = mask.reshape(h, w)
                 mask_t = torch.tensor(mask, device=device).unsqueeze(0).unsqueeze(0)
                 
                 # Where mask is True, use orig. Where False, keep baseline (curr_pix)
                 # curr_pix is already baseline.
                 # So we update:
                 current_inputs["pixel_values"] = torch.where(mask_t, orig_pix, curr_pix)
                 
            else:
                # Restore tokens
                current_inputs["input_ids"][batch_idx, curr_indices] = inputs["input_ids"][batch_idx, curr_indices]
                if "attention_mask" in current_inputs:
                     # Restore mask too? Usually yes if important token
                     current_inputs["attention_mask"][batch_idx, curr_indices] = 1 # inputs["attention_mask"][batch_idx, curr_indices]
            
            # Predict
            with torch.no_grad():
                if is_vision:
                    out = model(current_inputs["pixel_values"])
                else:
                    out = model(**current_inputs)
                raw = out.logits if hasattr(out, "logits") else out
                p = torch.softmax(raw, dim=-1)
                return p[batch_idx, original_pred_class].item()

        for step in range(1, steps + 1):
            frac = step / steps
            confidences.append(_conf_with_only(int(frac * total_features)))
            insertion_fractions.append(frac)

        # Compute AUC (higher = better for insertion)
        auc = float(trapezoid(confidences, insertion_fractions))

        # Sufficiency, ERASER definition (DeYoung et al., 2020): mean confidence LOST when keeping ONLY the top-k%
        # most relevant features, k in `bins` (lower = better). Returned as "sufficiency_topk".
        # "sufficiency" keeps its original meaning (confidence with 100% inserted), which is just the original
        # input again: the same for every attribution method.
        bin_losses = {k: original_conf - _conf_with_only(_n_top(k, total_features)) for k in bins}
        sufficiency_topk = float(np.mean(list(bin_losses.values())))

        return {
            "insertion_fractions": insertion_fractions,
            "confidences": confidences,
            "auc": auc,
            "final_confidence": confidences[-1],
            "sufficiency_topk": sufficiency_topk,
            "sufficiency_topk_bins": bin_losses,
            "sufficiency": float(confidences[-1]),
            "original_confidence": original_conf,
            "baseline_confidence": baseline_conf,
            "ranking": ranking,
            "interpretation": (
                f"AUC={auc:.3f} (higher=better). Keeping only the top {', '.join(f'{k:.0%}' for k in bins)} "
                f"most relevant features lost {sufficiency_topk:.1%} confidence on average (lower=better)."
            ),
        }
    
    @staticmethod
    def loo_correlation(
        model: nn.Module,
        inputs: Dict[str, torch.Tensor],
        relevance: Union[np.ndarray, torch.Tensor],
        batch_idx: int = 0,
        tokenizer: Optional[Any] = None,
        batch_size: int = 16,
        seed: Optional[int] = None,
        task_type: str = "text-classification",
        patch_size: int = 14  # For vision tasks: size of patches to remove
    ) -> Dict[str, Any]:
        """
        Leave-One-Out (LOO) feature importance correlation with attributions.
        
        Reference: Li et al. 2016 - Understanding Neural Networks through Representation Erasure
        https://arxiv.org/abs/1612.08220
        
        Definition: LOO_i = f(x) - f(x_without_i)
        Where f(x) = model prediction score
        
        Process:
        1. Compute LOO importance for each feature (token/patch)
        2. Compute Spearman correlation with attribution scores
        3. Higher correlation = better faithfulness
        
        For vision tasks:
        - Uses patch-level removal (default 14x14 patches for 224x224 images)
        - Aggregates relevance scores within each patch
        - This is more meaningful than pixel-level for CNNs with large receptive fields
        
        Args:
            model: PyTorch model
            inputs: Model inputs (input_ids/pixel_values, etc.)
            relevance: Attribution scores to compare against
            batch_idx: Which batch element to evaluate
            tokenizer: HuggingFace tokenizer (for text tasks)
            batch_size: Batch size for efficient perturbation processing
            seed: Random seed for deterministic behavior
            task_type: "classification" or "generation"
            patch_size: Size of patches to remove for vision tasks (e.g., 14 for 224x224 images)
            
        Returns:
            Dictionary with:
                - loo_scores: LOO importance scores
                - attribution_scores: Flattened attribution scores
                - correlation: Spearman correlation coefficient
                - p_value: Statistical significance (lower = more significant)
                - interpretation: Human-readable interpretation
        """
        # Ensure deterministic behavior
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
        
        # Detect modality and task
        is_vision = "pixel_values" in inputs
        is_generation = task_type == "generation" or "relevance_trace" in inputs
        device = next(model.parameters()).device
        
        # Get original prediction score
        model.eval()
        with torch.no_grad():
            if is_vision:
                outputs = model(inputs["pixel_values"])
            else:
                outputs = model(**inputs)
            
            logits = outputs.logits if hasattr(outputs, "logits") else outputs
            
            if is_generation:
                # For generation: explain the predicted next token
                # Use logits[batch_idx, -1, predicted_token]
                next_token_logits = logits[batch_idx, -1, :]  # Last position
                predicted_token = next_token_logits.argmax(dim=-1).item()
                original_score = next_token_logits[predicted_token].item()
            else:
                # For classification: use predicted class logit
                predicted_class = logits[batch_idx].argmax(dim=-1).item()
                original_score = logits[batch_idx, predicted_class].item()
        
        # Process relevance scores
        if isinstance(relevance, torch.Tensor):
            if relevance.dtype == torch.bfloat16:
                relevance = relevance.float()
            relevance = relevance.detach().cpu().numpy()
        
        # Handle different relevance shapes
        if relevance.ndim == 1:
            token_relevance = relevance
        elif relevance.ndim == 2:
            if is_vision:
                token_relevance = relevance  # (H, W)
            else:
                token_relevance = relevance[batch_idx]  # (seq_len,)
        elif relevance.ndim == 3:
            if is_vision:
                # (C, H, W) → (H, W) by summing over channels
                token_relevance = np.abs(relevance).sum(axis=0)
            else:
                # (batch, seq_len, hidden) → (seq_len,) by summing over hidden
                token_relevance = np.abs(relevance[batch_idx]).sum(axis=-1)
        else:
            raise ValueError(f"Unsupported relevance shape: {relevance.shape}")
        
        # For vision tasks: Convert to patch-level
        if is_vision:
            h, w = token_relevance.shape
            
            # Calculate number of patches
            num_patches_h = h // patch_size
            num_patches_w = w // patch_size
            
            # Trim to fit patches evenly
            h_trim = num_patches_h * patch_size
            w_trim = num_patches_w * patch_size
            token_relevance = token_relevance[:h_trim, :w_trim]
            
            # Reshape to patches and aggregate
            # (H, W) → (num_patches_h, patch_size, num_patches_w, patch_size)
            token_relevance = token_relevance.reshape(
                num_patches_h, patch_size, num_patches_w, patch_size
            )
            # Aggregate within each patch (sum of absolute values)
            # → (num_patches_h, num_patches_w)
            patch_relevance = np.abs(token_relevance).sum(axis=(1, 3))
            flat_relevance = patch_relevance.flatten()
            num_features = len(flat_relevance)
        else:
            # Text: Use token-level
            if is_generation:
                # For generation: keep ALL input tokens for LOO analysis
                # We want to see how each input token affects the prediction of the NEXT token
                # The predicted token is not part of the input sequence, so don't exclude anything
                pass  # Keep all input tokens
            flat_relevance = token_relevance.flatten()
            num_features = len(flat_relevance)
        
        # Compute LOO scores efficiently with batching
        loo_scores = []
        
        # Process in batches for efficiency
        for start_idx in range(0, num_features, batch_size):
            end_idx = min(start_idx + batch_size, num_features)
            batch_indices = list(range(start_idx, end_idx))
            
            # Create batch of perturbed inputs
            batch_inputs = []
            for feature_idx in batch_indices:
                perturbed_inputs = {k: v.clone() if isinstance(v, torch.Tensor) else v 
                                  for k, v in inputs.items()}
                
                if is_vision:
                    # Remove image patch
                    # feature_idx is the patch index in flattened patch array
                    patch_h_idx = feature_idx // num_patches_w
                    patch_w_idx = feature_idx % num_patches_w
                    
                    # Calculate pixel coordinates
                    pixel_h_start = patch_h_idx * patch_size
                    pixel_h_end = pixel_h_start + patch_size
                    pixel_w_start = patch_w_idx * patch_size
                    pixel_w_end = pixel_w_start + patch_size
                    
                    # Zero out the patch (mean in normalized space)
                    perturbed_inputs["pixel_values"][
                        batch_idx, :, pixel_h_start:pixel_h_end, pixel_w_start:pixel_w_end
                    ] = 0.0
                    
                else:
                    # Replace token with [MASK] or [UNK]
                    if tokenizer is not None:
                        mask_token_id = getattr(tokenizer, 'mask_token_id', None)
                        unk_token_id = getattr(tokenizer, 'unk_token_id', None)
                        replacement_id = mask_token_id if mask_token_id is not None else unk_token_id
                        if replacement_id is None:
                            replacement_id = 0  # Fallback to PAD
                    else:
                        replacement_id = 0  # PAD token
                    
                    perturbed_inputs["input_ids"][batch_idx, feature_idx] = replacement_id
                
                batch_inputs.append(perturbed_inputs)
            
            # Process batch
            batch_scores = []
            with torch.no_grad():
                for perturbed_inputs in batch_inputs:
                    if is_vision:
                        outputs = model(perturbed_inputs["pixel_values"])
                    else:
                        outputs = model(**perturbed_inputs)
                    
                    logits = outputs.logits if hasattr(outputs, "logits") else outputs
                    
                    if is_generation:
                        perturbed_score = logits[batch_idx, -1, predicted_token].item()
                    else:
                        perturbed_score = logits[batch_idx, predicted_class].item()
                    
                    # LOO importance = original_score - perturbed_score
                    loo_importance = original_score - perturbed_score
                    batch_scores.append(loo_importance)
            
            loo_scores.extend(batch_scores)
        
        loo_scores = np.array(loo_scores)
        
        # Compute correlation with attribution scores
        # For generation tasks, preserve sign information as it's meaningful
        # For other tasks, use absolute values for magnitude comparison
        if is_generation:
            # Use raw values - signs are meaningful for generation
            correlation, p_value = spearmanr(flat_relevance, loo_scores)
        else:
            # Use absolute values for classification tasks
            abs_relevance = np.abs(flat_relevance)
            abs_loo = np.abs(loo_scores)
            correlation, p_value = spearmanr(abs_relevance, abs_loo)
        
        # Handle NaN correlation (can happen if all values are identical)
        if np.isnan(correlation):
            correlation = 0.0
            p_value = 1.0
        
        # Interpretation
        if p_value < 0.05:
            significance = "statistically significant"
        else:
            significance = "not statistically significant"
            
        if correlation > 0.7:
            interp = f"Excellent correlation ({significance}) - attributions strongly match LOO importance"
        elif correlation > 0.5:
            interp = f"Good correlation ({significance}) - attributions reasonably match LOO importance"
        elif correlation > 0.3:
            interp = f"Moderate correlation ({significance}) - some agreement between attributions and LOO"
        elif correlation > 0:
            interp = f"Weak positive correlation ({significance}) - limited agreement"
        elif correlation > -0.3:
            interp = f"Weak negative correlation ({significance}) - attributions inversely related to importance"
        else:
            interp = f"Strong negative correlation ({significance}) - attributions strongly inversely related"
        
        return {
            "loo_scores": loo_scores,
            "attribution_scores": flat_relevance,
            "correlation": float(correlation),
            "p_value": float(p_value),
            "num_features": num_features,
            "original_score": original_score,
            "interpretation": f"Spearman ρ={correlation:.3f}, p={p_value:.4f}. {interp}",
        }
