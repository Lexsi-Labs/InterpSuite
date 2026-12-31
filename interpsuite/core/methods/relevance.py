import contextlib
import logging
import warnings as _warnings_module
import torch
import torch.nn as nn
from typing import Dict, Any, Optional
from interpsuite.core.methods.base import AttributionMethod, MethodRegistry
from interpsuite.core.target import TargetSpec, LogProbTarget, SpanLossTarget
from interpsuite.core.output import RawOutput

logger = logging.getLogger(__name__)

# Note: lxt is imported at module level for LRPMethod
try:
    import lxt
except ImportError:
    lxt = None

# DLBacktrace is NOT imported at module level to avoid loading it when only LRPMethod is needed
# It will be imported lazily when DLBacktraceMethod is accessed
_DLBacktrace = None
_dlbacktrace_import_attempted = False
_dlbacktrace_import_error = None  # the exception that stopped the import, kept for the error message


def _dlbacktrace_failure_reason(exc: BaseException) -> str:
    """One sentence that says why dl-backtrace could not be imported and what to do about it."""
    text = str(exc)
    missing = getattr(exc, "name", None) if isinstance(exc, ModuleNotFoundError) else None
    if missing and missing.split(".")[0] == "dl_backtrace":
        return "the 'dl-backtrace' package is not installed. Install it with: pip install dl-backtrace==0.1.13"
    if missing == "setuptools":
        return ("dl-backtrace needs 'setuptools' when it is imported (torch.utils.cpp_extension imports it), and "
                "this environment has none. Install it with: pip install setuptools")
    if "Ninja is required" in text:
        return ("dl-backtrace builds its kernel with 'ninja' when it is imported, and no ninja was found on PATH "
                f"({type(exc).__name__}: {text}). Install it with: pip install ninja. If it is installed in this "
                "environment, start Python from the activated environment or add its scripts directory to PATH.")
    if "Unknown CUDA arch" in text:
        return ("dl-backtrace compiles a CUDA kernel when it is imported, and the pinned torch 2.6.0 does not know "
                f"this GPU ({type(exc).__name__}: {text}). torch 2.6.0 supports GPUs up to compute capability 9.0; "
                "newer cards (RTX 50 series, RTX PRO 6000 Blackwell) need torch 2.7 or newer, which the pin of "
                "dl-backtrace excludes, so DLBacktrace cannot run on this GPU with this install. The installation "
                "page ('GPUs newer than torch 2.6.0') gives a torch 2.7.1 install with which dl-backtrace 0.1.13 "
                "builds and runs on such a card; read the caveat about its results there first.")
    if "CUDA_HOME" in text or "nvcc" in text or "cuda" in text.lower():
        return ("dl-backtrace compiles a CUDA kernel when it is imported, and that failed here "
                f"({type(exc).__name__}: {text}). DLBacktrace needs an NVIDIA GPU machine with the CUDA toolkit "
                "(nvcc) and a C++ compiler. It does not run on CPU-only machines; use LRPMethod there.")
    reason = f"importing dl-backtrace failed with {type(exc).__name__}: {text}"
    try:
        import torch
        if not torch.cuda.is_available():
            reason += (". torch sees no CUDA device here, and DLBacktrace needs an NVIDIA GPU machine with the CUDA "
                       "toolkit (nvcc) and a C++ compiler; use LRPMethod on a CPU-only machine")
    except Exception:
        pass
    return reason


def _put_ninja_on_path() -> None:
    """Let torch find the environment's own ninja.

    torch builds dl-backtrace's kernel with ninja and looks for it on PATH. The ``ninja`` package installs it in
    the environment's scripts directory, which is not on PATH when Python is started by its full path without
    activating the environment (a Jupyter kernel, a service, an IDE). The import then stops with "Ninja is
    required to load C++ extensions" although ninja is installed.
    """
    import os, shutil, sysconfig
    if shutil.which("ninja"):
        return
    scripts = sysconfig.get_path("scripts")
    if scripts and any(os.path.isfile(os.path.join(scripts, n)) for n in ("ninja", "ninja.exe")):
        os.environ["PATH"] = scripts + os.pathsep + os.environ.get("PATH", "")


def _import_dlbacktrace():
    """Lazy import DLBacktrace (called when DLBacktraceMethod is accessed).

    Never raises. dl-backtrace can fail at import for reasons other than a missing package (no setuptools,
    no CUDA toolkit for its import-time kernel build), so every exception is caught and kept;
    ``dlbacktrace_status()`` and the error raised by ``DLBacktraceMethod.explain`` report it.
    """
    global _DLBacktrace, _dlbacktrace_import_attempted, _dlbacktrace_import_error
    if _dlbacktrace_import_attempted:
        return _DLBacktrace

    _dlbacktrace_import_attempted = True
    _put_ninja_on_path()
    import warnings
    # dl-backtrace calls warnings.filterwarnings("ignore") when it is imported, which would silence every warning
    # in the process from then on, InterpSuite's own included. The filters are put back after the import.
    with warnings.catch_warnings():
        try:
            from dl_backtrace.pytorch_backtrace import DLBacktrace
            _DLBacktrace = DLBacktrace
        except Exception as first:
            try:
                from dl_backtrace import DLBacktrace
                _DLBacktrace = DLBacktrace
            except Exception:
                _DLBacktrace = None
                _dlbacktrace_import_error = first

    return _DLBacktrace


def dlbacktrace_status() -> Dict[str, Any]:
    """Whether DLBacktrace can be used here: ``{"available": bool, "reason": str or None}``."""
    available = _import_dlbacktrace() is not None
    reason = None if available else _dlbacktrace_failure_reason(_dlbacktrace_import_error or ImportError("unknown"))
    return {"available": available, "reason": reason}


def _recover_token_relevance(rel_obj: Dict[str, Any], node_io: Dict[str, Any], seq_len: int):
    """Token relevance from the node that consumes the word embeddings.

    On some graphs (seen on DistilBERT and BERT classifiers) dl-backtrace leaves the relevance of ``input_ids``
    and of the embedding lookups at zero: propagation stops at the node that adds the embeddings. That node
    stores one relevance block per input, so the block of the word-embedding input, summed over the hidden
    axis, is the relevance of each token. Returns ``(tensor of shape (1, T), source)`` or ``(None, None)``.
    """
    import numpy as np
    for name, io in (node_io or {}).items():
        if not isinstance(io, dict) or not str(name).startswith("embedding"):
            continue
        if "input_ids" not in (io.get("input_sources") or []):
            continue
        for child in io.get("output_children") or []:
            sources = list((node_io.get(child) or {}).get("input_sources") or [])
            block = rel_obj.get(child)
            if block is None or name not in sources:
                continue
            try:
                arr = block.detach().float().cpu() if torch.is_tensor(block) else torch.as_tensor(
                    np.array(block, dtype="float32"))
            except (ValueError, TypeError):
                continue
            if arr.ndim < 3 or arr.shape[0] != len(sources) or arr.shape[-2] != seq_len:
                continue
            slot = sources.index(name)
            tokens = arr[slot].reshape(-1, seq_len, arr.shape[-1]).sum(dim=-1)[:1]  # (1, T)
            if bool((tokens != 0).any()):
                return tokens, f"{child}[{slot}]"
    return None, None


# Largest difference between DLBacktrace's logits and the model's that still counts as the same forward pass.
_LOGIT_TOLERANCE = 0.05
_MASKED_LOGIT = 1e8  # no real logit is this large; a logits processor's "switched off" value is


def _first_token_check(model: nn.Module, inputs: Dict[str, Any], generated_ids: Any,
                       first_step_scores: Any = None) -> Optional[Dict[str, Any]]:
    """Does DLBacktrace's execution of the model reproduce the model at the first generated token?

    DLBacktrace generates with its own execution of the traced graph, and the relevance it returns explains that
    execution. One forward pass of the model is compared with it: the first generated token against the model's
    own greedy next token, and, when DLBacktrace returned its scores for that step, its logits against the
    model's. ``reproduces_model`` is the verdict: the logits agree within ``_LOGIT_TOLERANCE`` (or, without
    scores, the tokens agree). Returns ``None`` when there is nothing to compare (no generated token, or a batch
    of more than one prompt).
    """
    ids = inputs.get("input_ids") if isinstance(inputs, dict) else None
    if ids is None or generated_ids is None or ids.shape[0] != 1:
        return None
    generated = torch.as_tensor(generated_ids).reshape(-1)
    prompt_len = int(ids.shape[1])
    if generated.numel() <= prompt_len:
        return None
    dlb_token = int(generated[prompt_len])
    device = next(model.parameters()).device
    kwargs = {"input_ids": ids.to(device)}
    if inputs.get("attention_mask") is not None:
        kwargs["attention_mask"] = inputs["attention_mask"].to(device)
    with torch.no_grad():
        out = model(**kwargs)
    last = (out.logits if hasattr(out, "logits") else out)[0, -1].float()
    model_token = int(last.argmax())
    difference = None
    if first_step_scores is not None:
        scores = torch.as_tensor(first_step_scores).float().reshape(-1).to(last.device)
        if scores.numel() == last.numel():
            # dl-backtrace returns the scores after the model's generation-config processors. A repetition penalty
            # changes the logits of tokens that are in the prompt, and other processors switch single tokens off
            # with -inf or a huge negative number (min_new_tokens puts -1e9 on the end-of-sequence token);
            # neither says anything about the forward pass. So the comparison leaves out the prompt's tokens and
            # the tokens a processor switched off (a huge negative score). A wrong forward pass differs on the
            # rest, and a huge positive score is such a difference: it stays in the comparison.
            comparable = torch.isfinite(scores) & torch.isfinite(last) & (scores > -_MASKED_LOGIT)
            comparable[ids.reshape(-1).to(last.device)] = False
            if bool(comparable.any()):
                difference = float((scores - last)[comparable].abs().max())
    return {
        "dlbacktrace_token": dlb_token,
        "model_token": model_token,
        "match": dlb_token == model_token,
        "model_rank_of_dlbacktrace_token": int((last > last[dlb_token]).sum()) + 1,
        "largest_logit_difference": difference,
        "reproduces_model": (difference <= _LOGIT_TOLERANCE) if difference is not None else dlb_token == model_token,
    }


@contextlib.contextmanager
def _model_and_torch_state_restored(model: nn.Module):
    """Put back what dl-backtrace changes and leaves changed.

    dl-backtrace 0.1.13 calls ``model.requires_grad_(False)`` on the model it is given, so afterwards no parameter
    of the caller's model requires grad: gradient methods fail and a training loop updates nothing. It also sets
    the default dtype, the cuDNN and TF32 flags, deterministic algorithms and the gradient mode for the whole
    process. Everything is restored to what it was before the run.
    """
    flags = [(p, p.requires_grad) for p in model.parameters()]
    grad_mode = torch.is_grad_enabled()
    default_dtype = torch.get_default_dtype()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    backends = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
                torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    try:
        yield
    finally:
        for p, flag in flags:
            p.requires_grad_(flag)
        torch.set_grad_enabled(grad_mode)
        torch.set_default_dtype(default_dtype)
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
         torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32) = backends


@contextlib.contextmanager
def _causal_mask_left_as_built(inputs: Any):
    """Keep dl-backtrace from wiping the causal mask of fused attention.

    When the attention mask is on a CUDA device, transformers passes the causal mask of ``sdpa`` attention through
    ``AttentionMaskConverter._unmask_unattended``. That step only changes rows that are fully masked (left
    padding). dl-backtrace 0.1.13 executes the ``torch.all(..., dim=-1, keepdim=True)`` inside it without its
    arguments, which multiplies the whole mask by zero: the model then runs with no causal mask at all (measured:
    GPT-2 logits off by up to 76). For inputs without padding the step is the identity, so it is replaced by the
    identity while dl-backtrace traces and runs the model, and put back afterwards. Inputs with padding are left
    alone. Yields whether the replacement is active. The patch is global while it lasts: do not run other
    models in other threads of the same process during a DLBacktrace generation run.
    """
    mask = inputs.get("attention_mask") if isinstance(inputs, dict) else None
    converter = None
    if mask is None or not bool((torch.as_tensor(mask) == 0).any()):
        try:
            from transformers.modeling_attn_mask_utils import AttentionMaskConverter as converter
        except Exception:
            converter = None
    original = converter.__dict__.get("_unmask_unattended") if converter is not None else None
    if original is None:
        yield False
        return
    converter._unmask_unattended = staticmethod(lambda expanded_mask, min_dtype: expanded_mask)
    try:
        yield True
    finally:
        converter._unmask_unattended = original


def _report_mismatch(check: Dict[str, Any], config: Optional[Dict[str, Any]]) -> None:
    """A DLBacktrace generation run whose logits are not the model's.

    The relevance then explains a computation the model does not do, so the run stops with a ``RuntimeError``.
    With ``config={"allow_mismatch": True}`` the scores are returned and a ``RuntimeWarning`` is given instead.
    """
    import warnings
    config = config or {}
    tok = config.get("tokenizer")
    show = (lambda i: f"{i} ({tok.decode([i])!r})") if tok is not None else str
    gap = check["largest_logit_difference"]
    message = (
        "DLBacktrace's execution of the model does not reproduce the model on this input"
        + (f": its logits for the next token differ from the model's by up to {gap:.2f}" if gap is not None else "")
        + f". It generated token {show(check['dlbacktrace_token'])}; the model's own greedy next token is "
        f"{show(check['model_token'])}. The relevance would explain DLBacktrace's execution, not the model's "
        "prediction. Known causes: a padded input (dl-backtrace 0.1.13 wipes the causal mask of fused attention, "
        "and InterpSuite only prevents that for inputs without padding; pass one prompt without padding), "
        "config={'attention_implementation': 'loaded'}, or a repetition penalty in the model's generation config. "
        "See docs/methods/dlbacktrace.md.")
    if config.get("allow_mismatch"):
        warnings.warn(message + " The scores are returned because allow_mismatch is set "
                      "(raw.metadata['first_token_check']).", RuntimeWarning, stacklevel=3)
        return
    raise RuntimeError(message + " To get the scores anyway, pass config={'allow_mismatch': True}.")


def _dlbacktrace_unavailable() -> ImportError:
    return ImportError("DLBacktraceMethod cannot run: " + dlbacktrace_status()["reason"])

# MoE Backtrace is imported lazily inside DLBacktraceMethod.explain() to avoid
# triggering load_inline CUDA compilation at import time (which can hang on first run).
Backtrace = None  # sentinel; loaded on demand when use_moe=True

@MethodRegistry.register("LRP")
class LRPMethod(AttributionMethod):
    """
    Implements Layer-wise Relevance Propagation via multi-backend approach.

    Automatically selects appropriate backend based on model architecture:
    - LXT for transformers (BERT, GPT-2, Qwen, LLaMA, ViT)
    - Zennit for CNNs (VGG, ResNet, EfficientNet)
    """
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(name="LRP", config=config)
        self.backend = None
        self.arch_type = None

    def explain(self, model: nn.Module, inputs: Dict[str, torch.Tensor], target_spec: TargetSpec, **kwargs) -> RawOutput:
        """
        Compute LRP explanations using appropriate backend.
        
        Args:
            model: Model to explain
            inputs: Input tensors dict
            target_spec: Target specification for what to explain
            
        Returns:
            RawOutput with relevance values and metadata
        """
        from interpsuite.core.methods.lrp_backends import BackendSelector

        # Select and initialize the backend (again if this method object is reused on another model).
        if self.backend is None or getattr(self.backend, 'model', model) is not model:
            self.backend, self.arch_type = BackendSelector.select_backend(
                model, self.config
            )
        elif hasattr(self.backend, 'patch_model'):
            # LXT patches are undone after every call (see the `finally` below): re-apply them.
            self.backend.patch_model()
        
        # CRITICAL FIX: Set model to eval mode to disable Dropout
        # This ensures deterministic behavior during forward pass
        original_training = model.training
        model.eval()
        model.zero_grad()
        
        try:
            # Check if layer-wise relevance is requested
            return_layer_wise = self.config.get('return_layer_wise', False)
            
            # CRITICAL FIX: Remove double forward pass
            # Let the backend handle BOTH forward and backward passes
            # This prevents KV cache pollution and ensures consistent computational graph
            
            # Compute LRP using selected backend
            # Backend will do its own forward pass with proper configuration
            if not hasattr(self.backend, 'compute_lrp'):
                raise NotImplementedError(
                    f"The selected backend '{type(self.backend).__name__}' is missing the required 'compute_lrp' method."
                )
            
            # Check if backend accepts layer-wise parameters
            import inspect
            sig = inspect.signature(self.backend.compute_lrp)
            if 'return_layer_wise' in sig.parameters:
                relevance, metadata = self.backend.compute_lrp(inputs, target_spec, return_layer_wise=return_layer_wise)
            else:
                # Backend doesn't support layer-wise at all
                relevance, metadata = self.backend.compute_lrp(inputs, target_spec)
            
            # CRITICAL FIX: Use backend's target scalar (from its own forward pass)
            # Don't compute our own target scalar - it would be from a different forward pass
            # Add method-specific metadata
            metadata['method'] = self.name
            # Use backend's target_scalar_value (already in metadata from backend)
            
        finally:
            # CRITICAL FIX: Guarantee model state is restored even if compute_lrp crashes
            model.train(original_training)
            # LXT patches torch / transformers classes for the whole process. Undo it so that
            # gradient methods run later (IG, Saliency, Gradient x Input) are not silently changed.
            # Set config["keep_patched"] = True to leave the patch active after the call.
            if not self.config.get('keep_patched', False) and hasattr(self.backend, 'unpatch'):
                self.backend.unpatch()
        
        # CRITICAL: Use backend's target_scalar_value, not our own
        backend_target_scalar = metadata.get('target_scalar_value')
        if backend_target_scalar is None:
            raise RuntimeError(
                "Backend must return 'target_scalar_value' in metadata. "
                "This ensures we use the target from the backend's forward pass."
            )

        # Conservation: LRP passes the explained output down to the inputs, so the relevances should add up to
        # it. Recorded, not enforced: biases, normalisation layers and the softmax rule absorb part of the output
        # in most real models, so a gap is expected there (see docs/methods/lrp.md).
        try:
            if relevance.dim() >= 1 and relevance.shape[0] == 1:
                total = float(relevance.detach().float().sum())
                target_value = float(torch.as_tensor(backend_target_scalar).detach().float().sum())
                metadata["relevance_sum"] = total
                metadata["conservation_gap"] = (total - target_value) / (abs(target_value) + 1e-12)
        except Exception:  # never fail an explanation because the check could not be computed
            pass

        return RawOutput(
            values=relevance.detach(),
            method_name=self.name,
            target_scalar_value=backend_target_scalar,
            metadata=metadata
        )

@MethodRegistry.register("DLBacktrace")
class DLBacktraceMethod(AttributionMethod):
    """
    Implements DLBacktrace for high-fidelity relevance tracing in Transformers.
    Supports text classification, image classification, and generation tasks.
    
    DLBacktrace explains task-level behavior, not user-defined scalars.
    TargetSpec is metadata-only for DLBacktrace.
    """
    
    # Capability flags
    requires_target_spec = False  # DLBacktrace does not require TargetSpec validation
    requires_gradients = False    # DLBacktrace does not use gradients
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(name="DLBacktrace", config=config)

    def explain(self, model: nn.Module, inputs, target_spec: TargetSpec, **kwargs) -> RawOutput:
        """
        Explain model predictions using DLBacktrace.
        
        Args:
            model: Model to explain
            inputs: Either:
                    - Dict[str, Tensor]: Single batched input (batch_size >= 1)
                    - List[Dict[str, Tensor]]: List of individual prompts (no padding needed)
            target_spec: Target specification
            **kwargs: Additional arguments
            
        Returns:
            RawOutput with relevance values and metadata
        """
        # Check if inputs is a list of dicts (multi-prompt without padding)
        if isinstance(inputs, list):
            return self._explain_list(model, inputs, target_spec, **kwargs)
        else:
            return self._explain_single(model, inputs, target_spec, **kwargs)
    
    def _explain_list(self, model: nn.Module, inputs_list: list, target_spec: TargetSpec, **kwargs) -> RawOutput:
        """Process a list of prompts internally, accumulating and averaging relevance."""
        if not inputs_list:
            raise ValueError("inputs_list cannot be empty")
        
        # Process each prompt separately
        all_raw_outputs = []
        for idx, single_inputs in enumerate(inputs_list):
            raw_output = self._explain_single(model, single_inputs, target_spec, **kwargs)
            all_raw_outputs.append(raw_output)
        
        # Aggregate results
        return self._aggregate_raw_outputs(all_raw_outputs)
    
    def _aggregate_raw_outputs(self, all_raw_outputs: list) -> RawOutput:
        """Aggregate multiple RawOutput objects by averaging neuron scores."""
        if not all_raw_outputs:
            raise ValueError("No outputs to aggregate")
        
        first_output = all_raw_outputs[0]
        
        # Check if we have layer_wise_neuron_relevance data
        has_layer_wise = 'layer_wise_neuron_relevance' in first_output.metadata
        
        if not has_layer_wise:
            # For generation or other tasks without layer_wise_neuron_relevance,
            # we can't aggregate neuron scores. Just return the first output with a note.
            aggregated_metadata = dict(first_output.metadata)
            aggregated_metadata['multi_prompt_info'] = {
                'n_prompts': len(all_raw_outputs),
                'aggregation_strategy': 'first_prompt_only',
                'note': (
                    f'Multi-prompt aggregation not supported for this task/method. '
                    f'Returning first prompt output only. '
                    f'Total prompts: {len(all_raw_outputs)}'
                )
            }
            
            return RawOutput(
                values=first_output.values,
                method_name=first_output.method_name,
                target_scalar_value=first_output.target_scalar_value,
                metadata=aggregated_metadata
            )
        
        # CRITICAL: We cannot stack layer_wise_neuron_relevance directly because
        # different prompts have different sequence lengths:
        # Prompt 1: [1, 6, 8192], Prompt 2: [1, 7, 8192], etc.
        #
        # Solution: Convert to neuron scores first (which aggregates over seq dim),
        # then average the neuron scores across prompts.
        
        aggregated_neuron_scores = {}
        
        # Get neuron scores from each prompt and average
        for idx, raw_output in enumerate(all_raw_outputs):
            neuron_scores = raw_output.get_neuron_scores()  # Returns {layer: [neurons]}
            
            for layer_name, scores in neuron_scores.items():
                if layer_name not in aggregated_neuron_scores:
                    aggregated_neuron_scores[layer_name] = scores.clone()
                else:
                    # Verify shapes match before adding
                    if aggregated_neuron_scores[layer_name].shape != scores.shape:
                        raise RuntimeError(
                            f"Shape mismatch when aggregating neuron scores at layer '{layer_name}': "
                            f"prompt 0 has shape {aggregated_neuron_scores[layer_name].shape}, "
                            f"prompt {idx} has shape {scores.shape}. "
                            f"This should not happen after get_neuron_scores() aggregation. "
                            f"Please report this as a bug."
                        )
                    aggregated_neuron_scores[layer_name] += scores
        
        # Average
        n_prompts = len(all_raw_outputs)
        for layer_name in aggregated_neuron_scores:
            aggregated_neuron_scores[layer_name] /= n_prompts
        
        # Store aggregated neuron scores back as layer_wise_neuron_relevance
        # (with shape [1, 1, neurons] to match expected format)
        aggregated_layer_wise = {}
        for layer_name, scores in aggregated_neuron_scores.items():
            # Reshape to [1, 1, neurons] format
            aggregated_layer_wise[layer_name] = scores.unsqueeze(0).unsqueeze(0)
        
        # Build aggregated metadata
        aggregated_metadata = dict(first_output.metadata)
        aggregated_metadata['layer_wise_neuron_relevance'] = aggregated_layer_wise
        
        aggregated_metadata['multi_prompt_info'] = {
            'n_prompts': len(all_raw_outputs),
            'aggregation_strategy': 'neuron_scores_averaged',
            'note': f'Neuron scores averaged across {len(all_raw_outputs)} prompts'
        }
        
        return RawOutput(
            values=first_output.values,
            method_name=first_output.method_name,
            target_scalar_value=first_output.target_scalar_value,
            metadata=aggregated_metadata
        )
    
    def _explain_single(self, model: nn.Module, inputs: Dict[str, torch.Tensor], target_spec: TargetSpec, **kwargs) -> RawOutput:
        # dl-backtrace changes the model and global torch settings and does not put them back; see the helper.
        with _model_and_torch_state_restored(model):
            return self._explain_single_impl(model, inputs, target_spec, **kwargs)

    def _explain_single_impl(self, model: nn.Module, inputs: Dict[str, torch.Tensor], target_spec: TargetSpec, **kwargs) -> RawOutput:
        # Lazy import DLBacktrace when explain() is first called
        DLBacktrace = _import_dlbacktrace()
        if DLBacktrace is None:
            raise _dlbacktrace_unavailable()

        # dl-backtrace works in float32 only; another dtype fails deep inside its tracing with an unrelated message.
        other = next((p.dtype for p in model.parameters() if p.is_floating_point() and p.dtype != torch.float32), None)
        if other is not None:
            gigabytes = sum(p.numel() for p in model.parameters()) * 4 / 1e9
            raise ValueError(
                f"DLBacktrace needs a float32 model and this one is {str(other).replace('torch.', '')}. Cast it "
                f"with model.float() first: that is {gigabytes:.0f} GB of weights, and a DLBacktrace run uses about "
                "three times the weights in GPU memory. ImportanceScorer does the cast itself.")

        # DLBacktrace does not use gradients, so no need to zero_grad()
        
        # CRITICAL FIX: Save and restore model training state
        original_training = model.training
        model.eval()
        
        try:
            # Get dl_task early - needed for dynamic shapes configuration
            dl_task = self.config.get("dl_task") if self.config else None
            
            if dl_task is None:
                raise ValueError(
                    "DLBacktrace requires explicit 'dl_task' in config. "
                    "Valid tasks: 'text-classification', 'image-classification', 'generation'."
                )
            
            if dl_task not in ["text-classification", "image-classification", "generation"]:
                raise ValueError(
                    f"DLBacktrace requires explicit dl_task in ['text-classification', 'image-classification', 'generation'], "
                    f"got: {dl_task}"
                )
            
            # Prepare dynamic shapes
            is_vision = "pixel_values" in inputs
            input_ids = inputs.get("input_ids")
            attention_mask = inputs.get("attention_mask")

            # DLBacktrace requires deterministic mode for clean torch.fx export.
            # Without these, the FX graph contains ops like wrap_with_set_grad_enabled
            # and copy_ that DLBacktrace's execution engine can't handle.
            import os
            if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
                os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            _prev_flash = torch.backends.cuda.flash_sdp_enabled() if hasattr(torch.backends.cuda, 'flash_sdp_enabled') else None
            _prev_mem = torch.backends.cuda.mem_efficient_sdp_enabled() if hasattr(torch.backends.cuda, 'mem_efficient_sdp_enabled') else None
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)

            # Use CUDA if available
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            torch_device = next(model.parameters()).device

            # Wrap HF causal LM models so forward() returns logits tensor directly.
            # DLBacktrace uses torch.fx to trace the model graph. HF models return
            # CausalLMOutputWithPast (a dataclass), which breaks torch.fx tracing.
            # A proper nn.Module wrapper is traceable — this matches DLBacktrace's
            # own colab examples (QwenWrapper, LlamaWrapper, etc.).
            _is_hf_causal = hasattr(model, 'generate') and not is_vision
            if _is_hf_causal:
                class _LogitsWrapper(nn.Module):
                    def __init__(self, hf_model):
                        super().__init__()
                        self.model = hf_model
                    def forward(self, input_ids, attention_mask):
                        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits
                wrapped_model = _LogitsWrapper(model).to(torch_device).eval()
            else:
                wrapped_model = model

            # dl-backtrace 0.1.13 wipes the causal mask of fused (sdpa) attention on a CUDA device (see
            # _causal_mask_left_as_built), so its forward pass was not the model's. Two measures, for generation:
            #   1. the mask step that dl-backtrace mis-executes is replaced by the identity during its run;
            #   2. the run is checked against the model. If it does not reproduce the model's logits and the model
            #      is not already using eager attention, the run is repeated with eager attention, where the mask
            #      is an explicit part of the graph (the model's own setting is restored afterwards).
            # config={"attention_implementation": "loaded"} switches both off. The config is looked for on the
            # model and inside it, so a hand-written wrapper around a Hugging Face model is covered too.
            _hf_config = next((m.config for m in model.modules()
                               if hasattr(getattr(m, "config", None), "_attn_implementation")), None)
            _loaded_attention = getattr(_hf_config, "_attn_implementation", None)
            _auto = (dl_task == "generation" and not is_vision
                     and self.config.get("attention_implementation", "auto") == "auto")
            _greedy = (all(self.config.get(k) is None for k in ("temperature", "top_p", "top_k"))
                       and self.config.get("num_beams") in (None, 1))
            _attempts = [None]
            if _auto and _loaded_attention not in (None, "eager"):
                _attempts = [None, "eager"]
            # Padding: the mask step cannot be neutralised (with left padding it is not the identity), so the
            # fused path is wrong. Eager attention skips that step, so it goes first. If the run cannot be
            # checked against the model (sampling, beams, or more than one prompt), a wrong result would go
            # unnoticed, so the input is refused.
            _padded = attention_mask is not None and bool((attention_mask == 0).any())
            if _auto and _padded:
                _checkable = _greedy and input_ids is not None and input_ids.shape[0] == 1
                if not _checkable and not self.config.get("allow_mismatch"):
                    raise ValueError(
                        "DLBacktrace generation on a padded input cannot be checked against the model here "
                        "(the check needs one prompt and greedy decoding), and dl-backtrace 0.1.13 loses the "
                        "causal mask on padded inputs with fused attention. Pass one prompt at a time without "
                        "padding, or config={'allow_mismatch': True} to run anyway.")
                if _loaded_attention not in (None, "eager"):
                    _attempts = ["eager", None]
            attention_used = _loaded_attention
            _kept = None            # (context, results, check, attention) of the run that is returned
            _last_error = None
            _attempt_errors = []
            # Said here, before dl-backtrace runs: it switches warnings off while it works.
            if (dl_task in ("text-classification", "image-classification") and target_spec is not None
                    and type(target_spec).__name__ not in ("MaxLogitTarget", "GenerationTarget")
                    and not hasattr(target_spec, "class_idx")):
                _warnings_module.warn(
                    f"DLBacktrace explains the predicted class for {dl_task}: it does not use the "
                    f"{type(target_spec).__name__} that was given.",
                    RuntimeWarning, stacklevel=2)
            for _attempt, _attention in enumerate(_attempts):
                if _attention is not None:
                    _hf_config._attn_implementation = _attention
                try:
                  # dl-backtrace also switches warning categories off while it runs; catch_warnings restores them.
                  with _warnings_module.catch_warnings(), \
                          (_causal_mask_left_as_built(inputs) if _auto else contextlib.nullcontext(False)) as _mask_kept:
                      # Determine if MoE
                      use_moe = self.config.get("is_moe", False) if self.config else False
            
                      # 1. Initialize Context
                      if use_moe:
                          # Lazy import to avoid triggering load_inline CUDA compilation at module load time
                          try:
                              from dl_backtrace.moe_pytorch_backtrace import Backtrace as _Backtrace
                          except ImportError:
                              _Backtrace = None
                          if _Backtrace is None:
                              raise ImportError("dl_backtrace.moe_pytorch_backtrace.Backtrace is required for MoE models.")
                          Backtrace_cls = _Backtrace
                          # MoE Initialization pattern from user snippet
                          context = Backtrace_cls(
                              model=model,
                              model_type=self.config.get("model_type", "auto"),
                              device=device
                          )
                      else:
                          if DLBacktrace is None:
                              raise _dlbacktrace_unavailable()
                    
                          if is_vision:
                              # Vision Initialization pattern: model, input_for_graph
                              model_input = inputs["pixel_values"].to(torch_device)
                              context = DLBacktrace(model, input_for_graph=model_input, device=device,
                                                   verbose=False, collect_node_module_map=True)
                          else:
                              # Text Initialization pattern: model, (input_ids, attention_mask)
                              # Use attention_mask from input if provided, otherwise create default
                              if attention_mask is None:
                                  # Fallback: create default attention_mask (all ones)
                                  # This assumes all tokens are valid (no padding)
                                  import warnings
                                  warnings.warn(
                                      " WARNING: 'attention_mask' not provided for text-classification. "
                                      "Creating default attention_mask (all ones). "
                                      "For better results, provide attention_mask explicitly: "
                                      "tokenizer(text, return_tensors='pt', padding=True, truncation=True)",
                                      UserWarning,
                                      stacklevel=2
                                  )
                                  attention_mask = torch.ones_like(input_ids)

                              batch_size = input_ids.shape[0]
                              seq_len = input_ids.shape[1]
                              try:
                                   from torch.export import Dim
                              except ImportError:
                                   Dim = None

                              # Match DLBacktrace's official examples exactly:
                              # batch_dim = static 1 for single sample, dynamic otherwise
                              # seq_dim = Dim("seq", min=1, max=seq_len)
                              if Dim:
                                  batch_dim = 1 if batch_size == 1 else Dim("batch", min=1, max=batch_size)
                                  # A one-token prompt has no range to declare: Dim(min=1, max=1) is rejected by torch.export.
                                  seq_dim = Dim("seq", min=1, max=seq_len) if seq_len > 1 else 1
                                  dynamic_shapes = {
                                      "input_ids": {0: batch_dim, 1: seq_dim},
                                      "attention_mask": {0: batch_dim, 1: seq_dim},
                                  }
                              else:
                                  dynamic_shapes = None

                              # Move inputs to model's device for DLBacktrace initialization
                              input_tuple = (input_ids.to(torch_device), attention_mask.to(torch_device))
                              context = DLBacktrace(wrapped_model, input_tuple, dynamic_shapes=dynamic_shapes,
                                                   device=device, verbose=False, collect_node_module_map=True)

                      # Enforce explicit task + input compatibility
                      # DLBacktrace task must be explicit and fixed per run, independent of TargetSpec.
                      # TargetSpec defines the scalar target, NOT the DLBacktrace task.
                      # (dl_task already validated above before DLBacktrace initialization)
            
                      # Validate inputs based on task (prevent silent semantic misuse)
                      if dl_task == "text-classification":
                          if "input_ids" not in inputs or "attention_mask" not in inputs:
                              raise ValueError(
                                  "DLBacktrace text-classification requires 'input_ids' and 'attention_mask' in inputs"
                              )
                      elif dl_task == "generation":
                          if "input_ids" not in inputs:
                              raise ValueError(
                                  "DLBacktrace generation requires 'input_ids' in inputs"
                              )
                      elif dl_task == "image-classification":
                          if "pixel_values" not in inputs:
                              raise ValueError(
                                  "DLBacktrace image-classification requires 'pixel_values' in inputs"
                              )
            
                      # 3. Prepare run_task inputs
                      # Move inputs to model's device
                      runtime_inputs = {k: v.to(torch_device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
            
                      # For generation, DLBacktrace expects inputs as a dict
                      # For vision, pass pixel_values directly
                      if is_vision and "pixel_values" in runtime_inputs:
                          task_inputs = runtime_inputs["pixel_values"]
                      else:
                          # For text (classification and generation), pass as dict
                          task_inputs = runtime_inputs

                      task_kwargs = {
                          "debug": self.config.get("debug", False) if self.config else False,
                          "return_relevance": True,
                      }

                      # REQUIRED FIX: explicitly pass target class for text classification
                      if dl_task == "text-classification":
                          if hasattr(target_spec, "class_idx"):
                              task_kwargs["target"] = int(target_spec.class_idx)
                              task_kwargs["return_scores"] = True


            
                      if dl_task == "generation":
                          # Tokenizer (required for generation)
                          task_kwargs["tokenizer"] = self.config.get("tokenizer")
                          if task_kwargs["tokenizer"] is None:
                              raise ValueError(
                                  "DLBacktrace generation requires 'tokenizer' in config. "
                                  "Pass tokenizer when creating DLBacktraceMethod."
                              )
                
                          # Basic generation parameters
                          task_kwargs["max_new_tokens"] = self.config.get("max_new_tokens", 5)
                          task_kwargs["min_new_tokens"] = self.config.get("min_new_tokens", None)
                
                          # DLBacktrace-specific parameter (optional)
                          if "dlb_tokens_count" in self.config:
                              task_kwargs["dlb_tokens_count"] = self.config.get("dlb_tokens_count")
                
                          # Sampling parameters
                          task_kwargs["temperature"] = self.config.get("temperature", None)
                          task_kwargs["top_p"] = self.config.get("top_p", None)
                          task_kwargs["top_k"] = self.config.get("top_k", None)
                
                          # Beam search parameters
                          task_kwargs["num_beams"] = self.config.get("num_beams", None)
                          task_kwargs["num_return_sequences"] = self.config.get("num_return_sequences", None)
                          task_kwargs["length_penalty"] = self.config.get("length_penalty", None)
                          task_kwargs["early_stopping"] = self.config.get("early_stopping", None)
                
                          # Always return traces for generation
                          task_kwargs["return_relevance"] = True
                          task_kwargs["return_scores"] = True
                          task_kwargs["return_layerwise_output"] = self.config.get("return_layerwise_output", False)
                
                          # Remove None values to let DLBacktrace use its defaults
                          task_kwargs = {k: v for k, v in task_kwargs.items() if v is not None}
                
                      # 4. Execute
                      _debug = bool(self.config.get("debug", False)) if self.config else False
                      if _debug:
                          # Honor the legacy ``config={"debug": True}`` flag by surfacing
                          # InterpSuite's DEBUG logs (previously these went to stdout).
                          from interpsuite.utils.logging import configure_logging
                          configure_logging("DEBUG")
                          logger.debug("DLB: running run_task(task=%s)", dl_task)
                      with torch.no_grad():
                          results = context.run_task(
                              task=dl_task,
                              inputs=task_inputs,
                              **task_kwargs
                          )
                  _check = None
                  if dl_task == "generation" and _greedy:
                      _scores = results.get("scores_trace") or [None]
                      _check = _first_token_check(model, inputs, results.get("generated_ids"), _scores[0])
                  _reproduces = _check is None or _check["reproduces_model"]
                  if _kept is None or _reproduces:
                      _kept = (context, results, _check, _attention or _loaded_attention, bool(_mask_kept))
                  if _reproduces:
                      break
                  logger.info("DLBacktrace did not reproduce the model with %s attention (largest logit "
                              "difference %s).", _attention or _loaded_attention, _check["largest_logit_difference"])
                except Exception as _attempt_error:
                    _last_error = _attempt_error
                    _attempt_errors.append("with %s attention: %s: %s" % (
                        _attention or _loaded_attention, type(_attempt_error).__name__, str(_attempt_error)[:300]))
                    logger.info("DLBacktrace could not run this model with %s attention (%s: %s).",
                                _attention or _loaded_attention, type(_attempt_error).__name__,
                                str(_attempt_error)[:200])
                finally:
                    if _attention is not None:
                        _hf_config._attn_implementation = _loaded_attention
            if _kept is None:
                _all_errors = "; ".join(_attempt_errors)
                if "All export strategies failed" in _all_errors:
                    raise RuntimeError(
                        "DLBacktrace cannot be used on this model: dl-backtrace could not export it to a graph ("
                        + _all_errors + "). This is known for Gemma 3 and Phi-4-mini. Use LRPMethod or "
                        "IntegratedGradients for this model.") from _last_error
                if isinstance(_last_error, torch.OutOfMemoryError):
                    raise RuntimeError(
                        "DLBacktrace ran out of GPU memory. It needs the model in float32 and about three times "
                        "the weights in GPU memory; use a smaller model, a shorter input or a larger GPU ("
                        + _all_errors + ").") from _last_error
                if len(_attempt_errors) > 1:
                    raise RuntimeError("DLBacktrace could not run this model on this input, "
                                       + _all_errors) from _last_error
                raise _last_error
            context, results, first_token_check, attention_used, causal_mask_step_replaced = _kept
            if _debug:
                logger.debug("DLB: run_task done. results keys: %s",
                             list(results.keys()) if results else 'None')
                logger.debug("DLB: results type: %s", type(results))

            # Store the DLBacktrace context for visualization access
            dlbacktrace_context = context

            # ── Extract layer-wise neuron relevance from context.all_wt ──────────
            layer_wise_neuron_relevance_dlb: Dict[str, torch.Tensor] = {}
            layer_type_map_dlb: Dict[str, str] = {}
            try:
                all_wt = getattr(context, 'all_wt', None)
                fx_map = getattr(context, 'fx_node_to_module', None)
                if all_wt and fx_map:
                    import numpy as np
                    import re
                    
                    _debug_dlb = _debug

                    # STRATEGY: Extract ALL layers from fx_node_to_module (like IG does)
                    # This ensures fair comparison across methods
                    # Users can filter by layer_kind if they only want specific types
                    if _debug_dlb:
                        logger.debug("DLB: processing %d nodes from context.all_wt; "
                                     "fx_node_to_module has %d entries", len(all_wt), len(fx_map))

                    n_node_errors = 0
                    for node_name, rel_np in all_wt.items():
                        try:
                            if node_name not in fx_map:
                                continue
                            info = fx_map[node_name]
                            if not info or not isinstance(info, tuple) or len(info) < 2:
                                continue
                            path, type_str = info[0], info[1]
                            type_name = type_str.rsplit('.', 1)[-1] if isinstance(type_str, str) else ''
                            if not path or path == 'model' or path == '':
                                continue

                            # Convert all_wt entry to a tensor.
                            # all_wt stores INPUT activations to each layer.
                            # Image models: numpy array [batch, C, H, W] or [batch, C]
                            # Text models:  list of per-token 1D arrays [(hidden,), ...]
                            #               → stack to [seq_len, hidden], unsqueeze → [1, seq_len, hidden]
                            try:
                                t = torch.from_numpy(np.array(rel_np, dtype='float32'))
                            except (ValueError, TypeError):
                                # Inhomogeneous: text model variable-length sequence
                                try:
                                    t = torch.from_numpy(
                                        np.stack([np.array(x, dtype='float32') for x in rel_np])
                                    ).unsqueeze(0)  # [1, seq_len, hidden]
                                except Exception as conv_err:
                                    n_node_errors += 1
                                    logger.debug("DLB: could not convert all_wt entry for node "
                                                 "%s to a tensor (%s); skipping", node_name, conv_err)
                                    continue

                            if t.dim() < 1 or t.dim() > 4:
                                continue

                            # Only strip .slice(...)._modules. — preserve the full
                            # model attribute path so keys match what _get_module
                            # traverses in get_output_neuron_scores.
                            path = re.sub(r'\.slice\([^)]*\)\._modules\.', '.', path)
                            layer_wise_neuron_relevance_dlb[path] = t
                            layer_type_map_dlb[path] = type_name

                            if _debug_dlb:
                                logger.debug("DLB: %s→%s (%s): shape=%s",
                                             node_name, path, type_name, tuple(t.shape))

                        except Exception as node_err:
                            n_node_errors += 1
                            logger.debug("DLB: error processing node %s during layer-wise "
                                         "extraction: %s", node_name, node_err)

                    if n_node_errors:
                        logger.debug("DLB: skipped %d of %d nodes during layer-wise extraction",
                                     n_node_errors, len(all_wt))
                    if _debug_dlb:
                        logger.debug("DLB: extracted %d layer-wise tensors",
                                     len(layer_wise_neuron_relevance_dlb))
                        for name, tensor in list(layer_wise_neuron_relevance_dlb.items())[:5]:
                            logger.debug("DLB:   %s: shape=%s, sum=%.4f",
                                         name, tuple(tensor.shape), tensor.sum().item())
            except Exception as exc:
                # Layer-wise extraction is best-effort, but swallowing this silently
                # voids every per-layer / per-neuron score for the run, with no signal
                # to the caller. Surface it instead of passing.
                logger.warning(
                    "DLB: layer-wise neuron relevance extraction failed (%s); per-layer "
                    "and per-neuron scores will be unavailable for this run.", exc)

            # 5. Extract Relevance (task-specific)
            # DLBacktrace provides task-level relevance directly.
            # Do NOT aggregate channels, sum, or take abs - preserve semantics.
            
            if _debug: logger.debug("DLB: extracting relevance for task=%s", dl_task)
            token_relevance_source = "input_ids"
            if dl_task == "generation":
                if _debug:
                    logger.debug("DLB: results keys: %s",
                                 list(results.keys()) if isinstance(results, dict) else type(results))
                trace = results.get('relevance_trace', [])
                if _debug:
                    logger.debug("DLB: trace type=%s, len=%s",
                                 type(trace), len(trace) if trace else 0)
                if not trace:
                     raise RuntimeError("No relevance trace returned from DLBacktrace generation.")
                
                # For generation, we store the FULL trace, not just one step
                # This allows users to analyze all generation steps
                # The canonical projector will pass through the full trace
                relevance = trace  # Full step-wise trace: List[Dict[str, Tensor]]
                
                # Validate trace structure
                if not isinstance(relevance, list) or len(relevance) == 0:
                    raise RuntimeError(
                        f"DLBacktrace generation relevance_trace must be a non-empty list, "
                        f"got type: {type(relevance)}, length: {len(relevance) if isinstance(relevance, list) else 'N/A'}"
                    )
                
            elif dl_task == "text-classification":
                rel_obj = results.get('relevance', {})
                
                # Check if relevance is empty
                if not rel_obj:
                    raise RuntimeError(
                        f"DLBacktrace text-classification returned no relevance. "
                        f"Results keys: {list(results.keys())}. "
                        f"Ensure 'return_relevance=True' and 'target' are passed to run_task()."
                    )
                
                if isinstance(rel_obj, dict):
                     # Extract token-level relevance
                     relevance = rel_obj.get("input_ids")
                     if relevance is None:
                         raise RuntimeError(
                             "DLBacktrace text-classification must return token-level relevance under 'input_ids'. "
                             f"Got keys: {list(rel_obj.keys())}"
                         )
                     # dl-backtrace leaves 'input_ids' at zero on some graphs (DistilBERT, BERT). Read the
                     # token relevance from the node that consumes the word embeddings instead, and say so.
                     if not bool((torch.as_tensor(relevance) != 0).any()):
                         import warnings
                         recovered, source = _recover_token_relevance(
                             rel_obj, results.get("node_io") or {}, int(inputs["input_ids"].shape[1]))
                         if recovered is not None:
                             relevance = recovered
                             token_relevance_source = source
                             warnings.warn(
                                 "DLBacktrace returned zero relevance for 'input_ids' on this model; the token "
                                 f"scores are the relevance that node {source} assigns to the word embeddings, "
                                 "summed over the hidden axis (raw.metadata['token_relevance_source']).",
                                 RuntimeWarning, stacklevel=2)
                         else:
                             token_relevance_source = "input_ids (all zero)"
                             warnings.warn(
                                 "DLBacktrace returned zero relevance for every token on this model and no "
                                 "embedding-level relevance could be found; the token scores are all zero.",
                                 RuntimeWarning, stacklevel=2)
                else:
                     relevance = rel_obj
                     
            elif dl_task == "image-classification":
                rel_obj = results.get('relevance', {})
                if isinstance(rel_obj, dict):
                     # DLBacktrace vision models use input node name from the traced graph
                     # This is typically "x" (the parameter name in forward method)
                     # but may also be "pixel_values" depending on model wrapper
                     if "pixel_values" in rel_obj:
                         relevance = rel_obj["pixel_values"]
                     elif "x" in rel_obj:
                         # Canonical input node name for traced vision models
                         relevance = rel_obj["x"]
                     else:
                         raise RuntimeError(
                             "DLBacktrace image-classification must return input-level relevance "
                             "under 'pixel_values' or 'x' (traced input node). "
                             "Got keys: " + str(rel_obj.keys())
                         )
                else:
                     relevance = rel_obj
            else:
                raise ValueError(f"Unknown dl_task: {dl_task}")
            
            # Ensure it's a detached tensor (or list of dicts for generation)
            if dl_task == "generation":
                # Generation relevance is List[Dict[str, Tensor]]
                # Validate structure but don't convert
                if not isinstance(relevance, list):
                    raise RuntimeError(
                        f"DLBacktrace generation relevance must be a list (trace), got {type(relevance)}"
                    )
            elif isinstance(relevance, torch.Tensor):
                relevance = relevance.detach()
            else:
                relevance = torch.tensor(relevance).detach()
            
            # Validate tensor type (except for generation which uses list structure)
            if dl_task != "generation" and not isinstance(relevance, torch.Tensor):
                raise RuntimeError(
                    f"DLBacktrace {dl_task} must return tensor relevance, got {type(relevance)}"
                )

            if _debug:
                logger.debug("DLB: building metadata dict")
                logger.debug("DLB: layer_wise_neuron_relevance_dlb: %s, len=%d",
                             type(layer_wise_neuron_relevance_dlb),
                             len(layer_wise_neuron_relevance_dlb))
            metadata = {
                "dl_task": dl_task,
                "predictions": results.get("predictions"),
                "task": results.get("task", dl_task),
                "dlbacktrace_context": dlbacktrace_context,
                "layer_wise_neuron_relevance": layer_wise_neuron_relevance_dlb if layer_wise_neuron_relevance_dlb else {},
                "layer_type_map": layer_type_map_dlb if layer_type_map_dlb else {},
            }
            
            # For generation, record all generation-specific data
            if dl_task == "generation":
                relevance_trace = results.get("relevance_trace", [])
                if not relevance_trace:
                    raise RuntimeError(
                        "DLBacktrace generation must return 'relevance_trace' in results. "
                        "This is required for proper projection and auditability."
                    )
                metadata["relevance_trace"] = relevance_trace
                metadata["generated_ids"] = results.get("generated_ids")
                metadata["scores_trace"] = results.get("scores_trace")
                metadata["layerwise_output_trace"] = results.get("layerwise_output_trace")
                metadata["num_generation_steps"] = len(relevance_trace)
                metadata["attention_implementation"] = attention_used
                metadata["causal_mask_step_replaced"] = causal_mask_step_replaced
                # Greedy generation only: with sampling or beams the first token need not be the argmax, and
                # the scores of the step are no longer the raw logits.
                if _greedy:
                    check = first_token_check
                    metadata["first_token_check"] = check
                    if check is not None and not check["reproduces_model"]:
                        _report_mismatch(check, self.config)

                # Mark as sequential attribution if multiple tokens generated
                if len(relevance_trace) > 1:
                    metadata["sequential_attribution"] = True
            else:
                # For classification tasks, store generated_ids if present
                metadata["generated_ids"] = results.get("generated_ids")
                if dl_task == "text-classification":
                    metadata["token_relevance_source"] = token_relevance_source
            
            # Add MoE specific metadata
            if use_moe and hasattr(context, "all_layer_expert_relevance"):
                metadata["expert_relevance"] = context.all_layer_expert_relevance

            # DLBacktrace RawOutput invariant (mandatory)
            # Normalize relevance to exactly one key based on task
            # No tensors alone. No ambiguous dicts. No "x" fallback.
            # Do NOT aggregate channels, sum, or take abs - preserve semantics.
            if dl_task == "generation":
                # For generation, store the full trace (not a tensor)
                # This is a List[Dict[str, Tensor]] structure
                values = {"relevance_trace": relevance}
            elif dl_task == "text-classification":
                values = {"input_ids": relevance}
            elif dl_task == "image-classification":
                values = {"pixel_values": relevance}
            else:
                raise ValueError(f"Unknown dl_task: {dl_task}")

            # Global invariant: Enforce DLBacktrace semantic rules
            # These assertions crash loudly if violated
            assert None is None, (
                "DLBacktrace invariant violated: target_scalar_value must be None"
            )
            assert self.name == "DLBacktrace", (
                "DLBacktrace invariant violated: method name must be 'DLBacktrace'"
            )
            assert dl_task in ["text-classification", "image-classification", "generation"], (
                f"DLBacktrace invariant violated: dl_task must be one of the three supported tasks, got {dl_task}"
            )
            assert isinstance(values, dict) and len(values) == 1, (
                "DLBacktrace invariant violated: values must be a dict with exactly one key"
            )
            
            return RawOutput(
                values=values,
                method_name=self.name,
                target_scalar_value=None,  # DLBacktrace does not operate on a scalar
                metadata=metadata
            )
        
        finally:
            # Restore model training state and SDP settings
            model.train(original_training)
            if '_prev_flash' in dir() and _prev_flash is not None:
                torch.backends.cuda.enable_flash_sdp(_prev_flash)
            if '_prev_mem' in dir() and _prev_mem is not None:
                torch.backends.cuda.enable_mem_efficient_sdp(_prev_mem)


# Store reference to DLBacktraceMethod for lazy loading, then remove from namespace
_DLBacktraceMethod_class = DLBacktraceMethod
# Remove DLBacktraceMethod from module namespace so __getattr__ can intercept it
del DLBacktraceMethod


def __getattr__(name):
    """
    Module-level lazy import for DLBacktraceMethod.
    
    When someone imports DLBacktraceMethod from this module, we trigger
    the DLBacktrace import immediately. This allows:
    - from relevance import LRPMethod → DLBacktrace NOT imported
    - from relevance import DLBacktraceMethod → DLBacktrace IS imported
    """
    if name == "DLBacktraceMethod":
        # Import DLBacktrace when DLBacktraceMethod is accessed
        _import_dlbacktrace()
        # Return the actual class
        return _DLBacktraceMethod_class
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

