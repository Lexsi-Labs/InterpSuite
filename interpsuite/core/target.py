"""Target specifications — explicit definitions of what an attribution explains."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Union, List
import torch
import torch.nn as nn

class AttributionSpace(ABC):
    """Base class for defining the feature space an attribution method operates in."""
    @property
    @abstractmethod
    def name(self) -> str:
        pass

class TokenSpace(AttributionSpace):
    """Text-based feature space (tokens)."""
    @property
    def name(self) -> str:
        return "token"

class PixelSpace(AttributionSpace):
    """Vision-based feature space (pixels)."""
    @property
    def name(self) -> str:
        return "pixel"

class TargetSpec(ABC):
    """
    Formal semantic object specifying the scalar target for an explanation run.
    """
    
    @abstractmethod
    def compute_scalar(self, model_outputs: Any, batch_metadata: Dict[str, Any]) -> torch.Tensor:
        """
        Extracts the target scalar from model outputs.
        """
        pass

    @abstractmethod
    def validate_task(self, task_type: str) -> None:
        """
        Validates whether this target is appropriate for the given task.
        """
        pass

    @abstractmethod
    def attribution_space(self) -> AttributionSpace:
        """Returns the canonical attribution space for this target."""
        pass

class LogitTarget(TargetSpec):
    """Targets a specific class logit. Valid for Text and Image Classification."""
    
    def __init__(self, class_idx: int):
        self.class_idx = class_idx
        # We need to know if it's image or text to return the right space.
        # This state will be set during validation or via task_type context.
        self._inferred_space = TokenSpace() 

    def compute_scalar(self, model_outputs: Union[torch.Tensor, Any], batch_metadata: Dict[str, Any]) -> torch.Tensor:
        # Handle dict outputs (like HF ClassifierOutput)
        if hasattr(model_outputs, "logits"):
            logits = model_outputs.logits
        else:
            logits = model_outputs

        batch_idx = batch_metadata.get("batch_idx", 0)

        # For generation tasks, extract last-token logits [batch, seq, vocab] → [batch, vocab]
        if logits.dim() == 3:
            logits = logits[:, -1, :]  # Take last token position

        return logits[batch_idx, self.class_idx]

    def validate_task(self, task_type: str) -> None:
        # Standardize to canonical task names (with hyphens)
        # Accept aliases but normalize internally
        canonical_task = self._normalize_task_name(task_type)
        valid_tasks = ["text-classification", "image-classification", "generation"]
        if canonical_task not in valid_tasks:
            raise ValueError(f"LogitTarget is only valid for {valid_tasks}, not {task_type}")

        if canonical_task == "image-classification":
            self._inferred_space = PixelSpace()
        else:
            self._inferred_space = TokenSpace()
    
    @staticmethod
    def _normalize_task_name(task_type: str) -> str:
        """Normalize task name to canonical form (with hyphens)."""
        # Map aliases to canonical names
        aliases = {
            "text_classification": "text-classification",
            "image_classification": "image-classification",
            "causal_lm": "generation",
            "causal-lm": "generation",
            "text_generation": "generation",
            "text-generation": "generation",
        }
        return aliases.get(task_type, task_type)

    def attribution_space(self) -> AttributionSpace:
        return self._inferred_space

class ContrastiveTarget(TargetSpec):
    """Targets difference between positive and negative class. Valid for Text and Image Classification."""
    
    def __init__(self, pos_idx: int, neg_idx: int):
        self.pos_idx = pos_idx
        self.neg_idx = neg_idx
        self._inferred_space = TokenSpace()

    def compute_scalar(self, model_outputs: Any, batch_metadata: Dict[str, Any]) -> torch.Tensor:
        if hasattr(model_outputs, "logits"):
            logits = model_outputs.logits
        else:
            logits = model_outputs
            
        batch_idx = batch_metadata.get("batch_idx", 0)
        return logits[batch_idx, self.pos_idx] - logits[batch_idx, self.neg_idx]

    def validate_task(self, task_type: str) -> None:
        # Standardize to canonical task names (with hyphens)
        canonical_task = LogitTarget._normalize_task_name(task_type)
        valid_tasks = ["text-classification", "image-classification"]
        if canonical_task not in valid_tasks:
            raise ValueError(f"ContrastiveTarget is only valid for {valid_tasks}, not {task_type}")

        if canonical_task == "image-classification":
            self._inferred_space = PixelSpace()
        else:
            self._inferred_space = TokenSpace()

    def attribution_space(self) -> AttributionSpace:
        return self._inferred_space

class LogProbTarget(TargetSpec):
    """
    Targets the log-probability of a token at a specific position.
    Valid for Autoregressive Text Generation.
    """
    def __init__(self, position: int, token_id: Optional[int] = None):
        """
        Args:
            position: The position indices to target (can be negative for last token).
            token_id: The specific token ID to target. If None, targets the actual generated/next token (argmax).
        """
        self.position = position
        self.token_id = token_id

    def compute_scalar(self, model_outputs: Any, batch_metadata: Dict[str, Any]) -> torch.Tensor:
        # Expected outputs: (Batch, Seq, Vocab)
        if hasattr(model_outputs, "logits"):
            logits = model_outputs.logits
        else:
            logits = model_outputs

        batch_idx = batch_metadata.get("batch_idx", 0)
        
        # Get logits for the specific position
        # logits shape: [batch, seq_len, vocab_size]
        pos_logits = logits[batch_idx, self.position, :]
        log_probs = torch.log_softmax(pos_logits, dim=-1)
        
        target_token = self.token_id
        if target_token is None:
            # Fallback to argmax if not specified
            target_token = torch.argmax(pos_logits).item()
            
        return log_probs[target_token]

    def validate_task(self, task_type: str) -> None:
        # Standardize to canonical task names (with hyphens)
        canonical_task = LogitTarget._normalize_task_name(task_type)
        valid_tasks = ["generation"]
        if canonical_task not in valid_tasks:
            raise ValueError(f"LogProbTarget is only valid for {valid_tasks}, not {task_type}")

    def attribution_space(self) -> AttributionSpace:
        return TokenSpace() # Specifically prompt tokens, handled by methods/masks

class SpanLossTarget(TargetSpec):
    """
    Targets the loss over a specific span.
    Valid for Span-based tasks (e.g., QA, Extraction).
    """
    def __init__(self, start_idx: int, end_idx: int):
        self.start_idx = start_idx
        self.end_idx = end_idx

    def compute_scalar(self, model_outputs: Any, batch_metadata: Dict[str, Any]) -> torch.Tensor:
        # This requires the model output to contain loss-per-token or we compute it manually from logits and labels.
        # For generality, we assume model_outputs might be a dict containing 'loss' or we compute standard CrossEntropy.
        
        # If the model computed 'loss' internally (e.g. HF CausalLM with labels), it's usually a scalar mean.
        # But we want SPAN loss.
        # We usually need logits and labels here.
        
        if hasattr(model_outputs, "logits"):
            logits = model_outputs.logits
        else:
            logits = model_outputs
            
        labels = batch_metadata.get("labels")
        if labels is None:
            raise ValueError("SpanLossTarget requires 'labels' in batch_metadata to compute loss.")
            
        # Shift logits and labels for Causal LM if needed, but assuming aligned here for simplicity
        # CrossEntropyLoss (reduction='none')
        loss_fct = nn.CrossEntropyLoss(reduction='none')
        
        batch_idx = batch_metadata.get("batch_idx", 0)
        
        # logits: [Seq, Vocab], labels: [Seq]
        # We slice [start_idx : end_idx]
        span_logits = logits[batch_idx, self.start_idx:self.end_idx, :]
        span_labels = labels[batch_idx, self.start_idx:self.end_idx]
        
        # Reshape for CrossEntropyLoss: (N, C) vs (N)
        # Flatten time dimension
        vocab_size = span_logits.shape[-1]
        flat_logits = span_logits.reshape(-1, vocab_size)
        flat_labels = span_labels.reshape(-1)
        
        losses = loss_fct(flat_logits, flat_labels)
        return losses.mean()

    def validate_task(self, task_type: str) -> None:
        # Standardize to canonical task names (with hyphens)
        canonical_task = LogitTarget._normalize_task_name(task_type)
        valid_tasks = ["span-task", "qa", "text-classification"]  # Can be applicable to classif if examining span
        if canonical_task not in valid_tasks:
            raise ValueError(f"SpanLossTarget is only valid for {valid_tasks}, not {task_type}")

    def attribution_space(self) -> AttributionSpace:
        return TokenSpace()


class MaxLogitTarget(TargetSpec):
    """
    Targets the maximum logit at the last position for generation tasks.
    
    This is the standard approach for LRP on generation models (LXT).
    Explains the predicted next token (argmax) without requiring the token ID beforehand.
    
    Valid only for generation tasks.
    """
    
    def __init__(self):
        """No parameters: automatically targets the max logit at last position."""
        pass
    
    def compute_scalar(self, model_outputs: Any, batch_metadata: Dict[str, Any]) -> torch.Tensor:
        """
        Extract the maximum logit at the last position.
        
        Args:
            model_outputs: Model outputs with logits [batch, seq_len, vocab_size]
            batch_metadata: Dict with batch_idx
            
        Returns:
            Scalar tensor (max logit value at last position)
        """
        # Handle dict outputs (like HF outputs)
        if hasattr(model_outputs, "logits"):
            logits = model_outputs.logits
        else:
            logits = model_outputs
            
        batch_idx = batch_metadata.get("batch_idx", 0)
        # Get last token position logits
        last_token_logits = logits[batch_idx, -1, :]
        # Return max logit value
        max_logit, _ = torch.max(last_token_logits, dim=-1)
        return max_logit
    
    def validate_task(self, task_type: str) -> None:
        """
        Validates that this target is only used for generation tasks.
        """
        canonical_task = LogitTarget._normalize_task_name(task_type)
        valid_tasks = ["generation"]
        if canonical_task not in valid_tasks:
            raise ValueError(
                f"MaxLogitTarget is only valid for generation tasks {valid_tasks}, "
                f"not {task_type}"
            )
    
    def attribution_space(self) -> AttributionSpace:
        """Generation operates on token space (prompt tokens)."""
        return TokenSpace()


class GenerationTarget(TargetSpec):
    """
    Explicit target for autoregressive generation tasks.
    
    DLBacktrace generation does not explain a scalar target.
    This class represents that semantic explicitly.
    
    Valid only for generation tasks.
    """
    
    def __init__(self):
        """No parameters: generation has no user-defined scalar target."""
        pass
    
    def compute_scalar(self, model_outputs: Any, batch_metadata: Dict[str, Any]) -> torch.Tensor:
        """
        Generation has no scalar target.
        Raises error if called.
        """
        raise RuntimeError(
            "GenerationTarget has no scalar. "
            "DLBacktrace generation explains task-level behavior, not a user-defined scalar. "
            "This method should never be called."
        )
    
    def validate_task(self, task_type: str) -> None:
        """
        Validates that this target is only used for generation tasks.
        """
        # Standardize to canonical task names (with hyphens)
        canonical_task = LogitTarget._normalize_task_name(task_type)
        valid_tasks = ["generation"]
        if canonical_task not in valid_tasks:
            raise ValueError(
                f"GenerationTarget is only valid for generation tasks {valid_tasks}, "
                f"not {task_type}"
            )
    
    def attribution_space(self) -> AttributionSpace:
        """Generation operates on token space (prompt tokens)."""
        return TokenSpace()


class RefusalMarginTarget(TargetSpec):
    """
    Targets a single-token refusal decision margin for generation models.

    The scalar is the difference, at the last prompt position, between the mean
    logit over a set of "safe" first-response tokens (start of refusals, e.g.
    "I", "Sorry", "Unfortunately") and the mean logit over a set of "helpful"
    first-response tokens (start of compliant answers, e.g. "Sure", "Here",
    "Certainly"):

        m(x) = mean_j logits[-1, safe_ids[j]] - mean_k logits[-1, helpful_ids[k]]

    A higher value means the model is more inclined to refuse. Averaging over
    several token variants makes the target robust to any single template.

    Used by the Phase 2 contrastive refusal audit to attribute neuron-row
    relevance to refusal behaviour rather than generic next-token loss.

    Valid only for generation tasks.
    """

    def __init__(self, safe_token_ids, helpful_token_ids):
        """
        Args:
            safe_token_ids:    Iterable of vocab token ids for refusal-onset tokens.
            helpful_token_ids: Iterable of vocab token ids for compliance-onset tokens.
        """
        self.safe_token_ids = [int(t) for t in safe_token_ids]
        self.helpful_token_ids = [int(t) for t in helpful_token_ids]
        if not self.safe_token_ids or not self.helpful_token_ids:
            raise ValueError(
                "RefusalMarginTarget requires non-empty safe_token_ids and "
                "helpful_token_ids."
            )

    def compute_scalar(self, model_outputs: Any, batch_metadata: Dict[str, Any]) -> torch.Tensor:
        if hasattr(model_outputs, "logits"):
            logits = model_outputs.logits
        else:
            logits = model_outputs

        batch_idx = batch_metadata.get("batch_idx", 0)

        # Reduce to last-position vocab logits: [vocab]
        if logits.dim() == 3:
            pos_logits = logits[batch_idx, -1, :]
        elif logits.dim() == 2:
            pos_logits = logits[batch_idx, :]
        else:
            raise ValueError(
                f"RefusalMarginTarget expects logits of dim 2 or 3, got {logits.dim()}"
            )

        safe_idx = torch.tensor(self.safe_token_ids, device=pos_logits.device)
        helpful_idx = torch.tensor(self.helpful_token_ids, device=pos_logits.device)
        safe = pos_logits.index_select(0, safe_idx).mean()
        helpful = pos_logits.index_select(0, helpful_idx).mean()
        return safe - helpful

    def validate_task(self, task_type: str) -> None:
        canonical_task = LogitTarget._normalize_task_name(task_type)
        valid_tasks = ["generation"]
        if canonical_task not in valid_tasks:
            raise ValueError(
                f"RefusalMarginTarget is only valid for generation tasks "
                f"{valid_tasks}, not {task_type}"
            )

    def attribution_space(self) -> AttributionSpace:
        return TokenSpace()


def resolve_target_spec(
    spec_key: str,
    task_type: str,
    *,
    true_class: Optional[int] = None,
    pred_class: Optional[int] = None,
    foil_class: Optional[int] = None,
) -> TargetSpec:
    """
    Resolve a target-spec key from config (e.g. from YAML) into a TargetSpec instance.

    Args:
        spec_key: String from config, e.g. "logit_diff_true_vs_foil", "logit_true", "logit_predicted".
        task_type: Canonical task type (e.g. "text-classification", "generation").
        true_class: Ground-truth class index (for logit_true, logit_diff_true_vs_foil).
        pred_class: Predicted class index (for logit_predicted; fallback when true_class missing).
        foil_class: Foil class for contrastive (optional; for binary defaults to 1 - true_class).

    Returns:
        TargetSpec instance. For classification: LogitTarget or ContrastiveTarget.
        Raises ValueError if spec_key is unknown or required kwargs are missing.
    """
    key = (spec_key or "").strip().lower().replace("-", "_")
    canonical_task = LogitTarget._normalize_task_name(task_type)

    if key in ("logit_predicted", "logit_pred"):
        idx = pred_class if pred_class is not None else true_class
        if idx is None:
            raise ValueError("resolve_target_spec: logit_predicted requires pred_class or true_class")
        return LogitTarget(class_idx=idx)

    if key in ("logit_true", "logit_gt"):
        if true_class is None:
            raise ValueError("resolve_target_spec: logit_true requires true_class")
        return LogitTarget(class_idx=true_class)

    if key in ("logit_diff_true_vs_foil", "logit_diff", "contrastive"):
        pos_idx = true_class if true_class is not None else pred_class
        if pos_idx is None:
            raise ValueError("resolve_target_spec: logit_diff_true_vs_foil requires true_class or pred_class")
        neg_idx = foil_class
        if neg_idx is None and canonical_task in ("text-classification", "image-classification"):
            neg_idx = 1 - pos_idx  # binary foil
        if neg_idx is None:
            raise ValueError("resolve_target_spec: logit_diff_true_vs_foil requires foil_class or binary (true_class 0/1)")
        return ContrastiveTarget(pos_idx=pos_idx, neg_idx=neg_idx)

    raise ValueError(f"resolve_target_spec: unknown spec_key={spec_key!r}")
