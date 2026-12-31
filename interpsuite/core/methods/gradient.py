import inspect
import logging
import warnings
import torch
import torch.nn as nn
from typing import Dict, Any, Optional, List
from interpsuite.core.methods.base import AttributionMethod, MethodRegistry
from interpsuite.core.target import TargetSpec
from interpsuite.core.output import RawOutput

from interpsuite.adapters.model_adapter import ModelAdapter
from interpsuite.core.modality import get_modality_for_inputs, get_modality_for_task, MODALITY_REGISTRY
from interpsuite.core.layer_discovery import get_attribution_layers
from interpsuite.core.layer_utils import get_module_path, filter_layer_wise

logger = logging.getLogger(__name__)


def _call_model(model: nn.Module, inputs: Dict[str, Any]):
    """``model(**inputs)``, except for a model whose ``forward`` cannot take the leaf input by name.

    torchvision models and ``nn.Sequential`` take the image positionally (``forward(x)``), so
    ``model(pixel_values=x)`` raises a TypeError on them. Such a model gets the leaf input (``pixel_values``)
    as its first positional argument, the same rule the LRP backend uses. Models whose ``forward`` names the
    key or takes ``**kwargs`` (Hugging Face models) are called exactly as before.
    """
    leaf = next((m.input_key for m in MODALITY_REGISTRY.values()
                 if m.is_leaf_input and inputs.get(m.input_key) is not None), None)
    if leaf is not None:
        try:
            params = inspect.signature(model.forward).parameters
        except (TypeError, ValueError):
            params = None
        if params is not None and leaf not in params and not any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            rest = {k: v for k, v in inputs.items() if k != leaf}
            return model(inputs[leaf], **rest)
    return model(**inputs)

class GradientBasedMethod(AttributionMethod):
    """
    Base class for methods that require gradients.
    Uses modality registry to support any modality (text, image, audio, etc.):
    leaf-input modalities (e.g. pixel_values) get gradients w.r.t. input;
    token modalities (e.g. input_ids) use the model's embedding layer.
    """
    
    def _locate_target_tensor(self, model: nn.Module, inputs: Dict[str, torch.Tensor], task_type: Optional[str] = None):
        """
        Identifies the tensor to compute gradients w.r.t. via modality registry.
        When task_type is given (e.g. image-captioning), use it to pick modality when inputs have both image+text.
        """
        if task_type:
            from interpsuite.core.modality import normalize_task_name
            modality = get_modality_for_task(normalize_task_name(task_type))
        else:
            modality = get_modality_for_inputs(inputs)
        if modality is not None:
            key = modality.input_key
            if modality.is_leaf_input:
                tensor = inputs[key].detach().requires_grad_(True)
                inputs[key] = tensor
                return tensor, True
            # Non-leaf: use embedding layer (text/token modalities)
            if key == "input_ids":
                embed_layer = ModelAdapter.get_embedding_layer(model)
                if embed_layer is None:
                    raise AttributeError(
                        "Could not find embedding layer for text model. "
                        "Ensure model has standard embedding attributes or 'get_input_embeddings' method."
                    )
                return embed_layer, False
            # Other non-leaf modalities: fallback to inputs_embeds if present
            if "inputs_embeds" in inputs:
                return inputs["inputs_embeds"], True
            raise ValueError(
                f"Modality '{modality.label}' uses non-leaf input key '{key}' but no embedding layer or 'inputs_embeds' found."
            )
        if "inputs_embeds" in inputs:
            return inputs["inputs_embeds"], True
        raise ValueError(
            f"Unsupported input format. No registered modality matched. "
            f"Expected one of: {[m.input_key for m in MODALITY_REGISTRY.values()]}. "
            "Register new modalities via interpsuite.core.modality.register_modality()."
        )



def _keep_embedding_output_in_graph(module, args, output):
    """Forward hook for the embedding layer: make its output require grad when it does not.

    With frozen parameters (``model.requires_grad_(False)``, which dl-backtrace also leaves behind) and integer
    token ids as the only input, nothing in the forward pass requires grad, and ``backward()`` stops with
    "element 0 of tensors does not require grad". The gradient with respect to the embeddings is what these
    methods need, so the embeddings are made the start of the graph.
    """
    if torch.is_tensor(output) and not output.requires_grad:
        output.requires_grad_(True)

@MethodRegistry.register("Saliency")
class Saliency(GradientBasedMethod):
    """
    Saliency / Vanilla Gradients.
    """
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(name="Saliency", config=config)

    def explain(self, model: nn.Module, inputs: Dict[str, torch.Tensor], target_spec: TargetSpec, **kwargs) -> RawOutput:
        model.zero_grad()
        task_type = kwargs.get("task_type")
        
        # Ensure inputs are on the same device as the model
        model_device = next(model.parameters()).device
        device_inputs = {}
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                device_inputs[k] = v.to(model_device)
            else:
                device_inputs[k] = v
        
        target_tensor, is_leaf_input = self._locate_target_tensor(model, device_inputs, task_type=task_type)
        
        # Setup hooks or requires_grad
        handle = None
        grads = []
        
        if is_leaf_input:
            # target_tensor is the input tensor itself (e.g. pixels)
            # We must enable grad on it. 
            # Note: Manipulating input dict tensor in-place might be risky if reused, so clone.
            # But inputs usually come from a dataloader.
            if not target_tensor.requires_grad:
                target_tensor.requires_grad_(True)
            
            def leaf_hook(grad):
                grads.append(grad)
                
            # If it's a leaf, we used to rely on .grad, but register_hook is safer
            target_tensor.register_hook(leaf_hook)
            
        else:
            # target_tensor is a Module (Embedding Layer)
            def bwd_hook(module, grad_input, grad_output):
                # grad_output[0] is gradient w.r.t output of embedding layer (i.e. w.r.t embeddings)
                grads.append(grad_output[0])
            graph_handle = target_tensor.register_forward_hook(_keep_embedding_output_in_graph)
            handle = target_tensor.register_full_backward_hook(bwd_hook)

        try:
            with torch.enable_grad():      # also when the caller is inside torch.no_grad()
                # Forward
                outputs = _call_model(model, device_inputs)
                logits = outputs.logits if hasattr(outputs, "logits") else outputs

                # Target
                target_scalar = target_spec.compute_scalar(logits, {"batch_idx": 0})

                # Backward
                target_scalar.backward()
        finally:
            if handle:
                handle.remove()
                graph_handle.remove()
        
        # Get gradient
        if not grads:
            # Fallback if leaf hook didn't fire (sometimes happens if retained_graph=False)
            if is_leaf_input and target_tensor.grad is not None:
                raw_attribution = target_tensor.grad.detach()
            else:
                raise RuntimeError("No gradients captured.")
        else:
            raw_attribution = grads[0].detach()

        return RawOutput(
            values=raw_attribution,
            method_name=self.name,
            target_scalar_value=target_scalar.item(),
            metadata={"abs": True}
        )

@MethodRegistry.register("GradientXInput")
class GradientXInput(GradientBasedMethod):
    """
    Gradient * Input.
    """
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(name="GradientXInput", config=config)

    def explain(self, model: nn.Module, inputs: Dict[str, torch.Tensor], target_spec: TargetSpec, **kwargs) -> RawOutput:
        model.zero_grad()
        task_type = kwargs.get("task_type")
        
        # Ensure inputs are on the same device as the model
        model_device = next(model.parameters()).device
        device_inputs = {}
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                device_inputs[k] = v.to(model_device)
            else:
                device_inputs[k] = v
        
        target_tensor, is_leaf_input = self._locate_target_tensor(model, device_inputs, task_type=task_type)
        
        # We use hooks (Method 2) because it works for ANY model without knowing 'bert.embeddings' path
        # But we ensure we compute (Feature * Gradient)
        
        features = []
        grads = []
        handles = []
        
        if is_leaf_input:
            # VISION / PIXELS
            if not target_tensor.requires_grad:
                target_tensor.requires_grad_(True)
            
            features.append(target_tensor) # Feature is input itself
            
            def leaf_hook(grad):
                grads.append(grad)
                return grad
            target_tensor.register_hook(leaf_hook)
            
        else:
            # TEXT / EMBEDDINGS
            # Hook the embedding layer output
            def fwd_hook(module, input, output):
                features.append(output)
            
            def bwd_hook(module, grad_input, grad_output):
                # grad_output[0] is dL/d(Output) = dL/d(Embedding)
                grads.append(grad_output[0])
            
            handles.append(target_tensor.register_forward_hook(_keep_embedding_output_in_graph))
            handles.append(target_tensor.register_forward_hook(fwd_hook))
            handles.append(target_tensor.register_full_backward_hook(bwd_hook))

        try:
            with torch.enable_grad():      # also when the caller is inside torch.no_grad()
                # Forward
                outputs = _call_model(model, device_inputs)
                logits = outputs.logits if hasattr(outputs, "logits") else outputs

                # Target
                target_scalar = target_spec.compute_scalar(logits, {"batch_idx": 0})

                # Backward
                target_scalar.backward()
        finally:
            # Cleanup
            for h in handles: h.remove()
        
        # Retrieve Logic
        if not grads:
            if is_leaf_input and target_tensor.grad is not None:
                grad_val = target_tensor.grad.detach()
            else:
                # Should warn ideally
                grad_val = torch.zeros_like(features[0])
        else:
            grad_val = grads[0].detach()

        features_val = features[0].detach()
        
        # Compute Attribution: Feature * Gradient
        raw_attribution = features_val * grad_val
        
        # IMPORTANT: Reduce for Text?
        # User Code explicitly sums over dim=-1 for Text.
        # "Sum over embedding dimension to get token-level relevance"
        if not is_leaf_input and raw_attribution.ndim == 3:
             # (Batch, Seq, Dim) -> (Batch, Seq)
             raw_attribution = raw_attribution.sum(dim=-1)
        
        return RawOutput(
            values=raw_attribution,
            method_name=self.name,
            target_scalar_value=target_scalar.item(),
            metadata={"operator": "mul"}
        )

@MethodRegistry.register("IntegratedGradients")
class IntegratedGradients(GradientBasedMethod):
    """
    Integrated Gradients (Sundararajan et al. 2017).
    Standard implementation using generic embedding interpolation.
    
    Supports layer-wise analysis to show which layers contribute most to predictions.

    Text start (config["baseline"]): "auto" (default: for generation EOS, else PAD, else BOS; otherwise PAD, else EOS, else BOS; else a zero vector), "pad", "eos",
    "bos", "zero" or a token id. Generation starts from EOS because, with n_steps=256, it added up to
    f(input) - f(baseline) within 1% (median) on Llama-3.2-3B and Llama-3.1-8B, while their PAD token was about
    as far off as a zero vector; baseline="pad" gives the earlier start. It is not a guarantee
    (Qwen3-8B stayed 43 to 90% off), so check the sum. Models with scaled embeddings (Gemma) always start from zero.
    See docs/methods/integrated-gradients.md.
    """
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(name="IntegratedGradients", config=config)
        self.n_steps = config.get("n_steps", 50) if config else 50
        self.return_layer_wise = config.get("return_layer_wise", False) if config else False
        # Avoid printing identical hook summaries on every sequential step.
        self._layer_hook_summary_printed = False

    @staticmethod
    def _model_token_id(model, attr):
        """`attr` (e.g. "pad_token_id") from the first Hugging Face config found (handles wrapper modules).

        A list value (some configs list several eos ids) gives its first integer; anything else gives None.
        """
        for sub in model.modules():
            cfg = getattr(sub, "config", None)
            if cfg is not None and hasattr(cfg, attr):
                tid = getattr(cfg, attr)
                if isinstance(tid, (list, tuple)):
                    tid = next((t for t in tid if isinstance(t, int) and not isinstance(t, bool)), None)
                return tid if isinstance(tid, int) and not isinstance(tid, bool) else None
        return None

    @staticmethod
    def _model_pad_token_id(model):
        """pad_token_id from the first Hugging Face config found (handles wrapper modules)."""
        return IntegratedGradients._model_token_id(model, "pad_token_id")

    def _forward_with_embeds_support(self, model, step_inputs, is_leaf_input):
        """
        Forward pass that handles multimodal models (e.g. Gemma3ForConditionalGeneration).
        
        Multimodal models wrap a text backbone (model.model) + lm_head but their
        top-level forward() may not correctly route inputs_embeds for text-only
        inference. This method detects such models and routes through the text
        backbone directly.
        """
        if (not is_leaf_input and 
            'inputs_embeds' in step_inputs and
            step_inputs.get('inputs_embeds') is not None):
            
            # Unwrap to find the actual model
            actual_model = model
            if hasattr(model, 'model') and not hasattr(model, 'config'):
                actual_model = model.model
            
            is_multimodal = (
                'ConditionalGeneration' in type(actual_model).__name__ and
                hasattr(actual_model, 'model') and 
                hasattr(actual_model, 'lm_head')
            )
            
            if is_multimodal:
                text_model = actual_model.model
                lm_head = actual_model.lm_head
                
                text_kwargs = {}
                if 'attention_mask' in step_inputs:
                    text_kwargs['attention_mask'] = step_inputs['attention_mask']
                text_kwargs['inputs_embeds'] = step_inputs['inputs_embeds']
                text_kwargs['use_cache'] = False
                
                hidden_output = text_model(**text_kwargs)
                
                if isinstance(hidden_output, tuple):
                    last_hidden = hidden_output[0]
                elif hasattr(hidden_output, 'last_hidden_state'):
                    last_hidden = hidden_output.last_hidden_state
                else:
                    last_hidden = hidden_output
                
                logits = lm_head(last_hidden)
                
                class _LogitsOutput:
                    pass
                out = _LogitsOutput()
                out.logits = logits
                return out
        
        return _call_model(model, step_inputs)
        
    def explain(self, model: nn.Module, inputs: Dict[str, torch.Tensor], target_spec: TargetSpec, **kwargs) -> RawOutput:
        model.zero_grad()
        task_type = kwargs.get("task_type")
        
        # Ensure inputs are on the same device as the model
        model_device = next(model.parameters()).device
        device_inputs = {}
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                device_inputs[k] = v.to(model_device)
            else:
                device_inputs[k] = v
        
        target_tensor, is_leaf_input = self._locate_target_tensor(model, device_inputs, task_type=task_type)

        # Resolve the leaf input key (e.g. pixel_values, features) so the
        # interpolation loop injects the correct key for ANY leaf modality,
        # not only vision. Falls back to pixel_values for backward compatibility.
        leaf_key = "pixel_values"
        if is_leaf_input:
            from interpsuite.core.modality import normalize_task_name as _ntn
            _mod = (get_modality_for_task(_ntn(task_type)) if task_type
                    else get_modality_for_inputs(device_inputs))
            if _mod is not None:
                leaf_key = _mod.input_key

        # Baseline
        if is_leaf_input:
            # Leaf modalities (vision pixels, tabular features): zero baseline
            input_data = target_tensor
            baseline_data = torch.zeros_like(input_data)
            baseline_desc = "zero"
        else:
            # Text: Embedding Layer
            # We need to compute initial embeddings
            # We can't use hooks effectively for IG loop because we need to MODIFY input.
            # So we move to injecting 'inputs_embeds'.
            
            # 1. Get Input Embeddings
            # We can run partial forward? No, safer to just use embedding layer.
            # target_tensor IS the embedding layer module
            input_ids = device_inputs["input_ids"]
            input_data = target_tensor(input_ids) # (Batch, Seq, Dim)
            
            # 2. Get Baseline Embeddings
            # Models with custom embedding classes that reject token ids
            # (e.g. Gemma3TextScaledWordEmbedding) always use the zero vector.
            # config["baseline"]: "auto" (default) | "pad" | "eos" | "bos" | "zero" | <token id>
            #   auto: for generation the model's eos token, else pad, else bos; for other tasks pad, else eos,
            #         else bos; else a zero vector.
            # Token id 0 is never used as a default: for GPT-2 / Qwen / Llama-3 vocabularies id 0 is "!",
            # which would explain the prediction relative to a sentence of exclamation marks.
            # A zero vector is a poor start for text: at a tiny fraction of the input, each RMSNorm layer
            # multiplies it by about 1/sqrt(eps), so the logit moves by several units before the first step of any
            # grid, and IG's scores stop adding up to f(input) - f(baseline) (docs/methods/integrated-gradients.md).
            _embed_class = type(target_tensor).__name__
            _force_zero = 'Scaled' in _embed_class or 'Gemma' in _embed_class
            baseline_cfg = self.config.get("baseline", "auto") if self.config else "auto"
            explicit_id = isinstance(baseline_cfg, int) and not isinstance(baseline_cfg, bool)
            if not explicit_id and baseline_cfg not in ("auto", "pad", "eos", "bos", "zero"):
                raise ValueError("IntegratedGradients baseline must be 'auto', 'pad', 'eos', 'bos', 'zero' or a token "
                                 f"id; got {baseline_cfg!r}")
            vocab = getattr(target_tensor, "num_embeddings", None)

            def _in_vocab(tid):
                return tid is not None and tid >= 0 and (vocab is None or tid < vocab)

            def _config_token(kind):
                tid = self._model_token_id(model, f"{kind}_token_id")
                return tid if _in_vocab(tid) else None   # e.g. Llama configs use pad_token_id = -1 for "no pad"

            if explicit_id and not _in_vocab(baseline_cfg):
                raise ValueError(f"IntegratedGradients baseline token id {baseline_cfg} is outside the "
                                 f"embedding table (size {vocab}).")
            if _force_zero and (explicit_id or baseline_cfg in ("pad", "eos", "bos")):
                # Asked for a token start on a model that always starts from zero: say so instead of silently
                # running from the zero vector while the user believes a token was used.
                raise ValueError(f"IntegratedGradients baseline={baseline_cfg!r} is not supported for this model: "
                                 f"its embedding class ({_embed_class}) is scaled (e.g. Gemma), and IG always "
                                 "starts such models from a zero vector. Use baseline='auto' or 'zero'.")
            token_id, baseline_source = None, "zero"
            if explicit_id:
                token_id, baseline_source = baseline_cfg, "explicit"
            elif baseline_cfg in ("pad", "eos", "bos"):
                token_id, baseline_source = _config_token(baseline_cfg), baseline_cfg
                if token_id is None:
                    raise ValueError(f"IntegratedGradients baseline='{baseline_cfg}' but the model config has no "
                                     f"valid {baseline_cfg}_token_id; use baseline='auto', 'zero' or an explicit "
                                     "token id.")
            elif baseline_cfg == "auto":
                # Generation starts from the EOS token: on the three Llama models measured it left a smaller
                # completeness gap than the PAD token. Other tasks
                # keep PAD first; baseline="pad" restores the old order for generation.
                from interpsuite.core.modality import normalize_task_name as _norm_task
                _order = ("eos", "pad", "bos") if task_type and _norm_task(task_type) == "generation" else ("pad", "eos", "bos")
                for kind in _order:
                    token_id = _config_token(kind)
                    if token_id is not None:
                        baseline_source = kind
                        break

            if _force_zero or baseline_cfg == "zero" or token_id is None:
                if baseline_cfg == "auto":
                    warnings.warn(
                        "IntegratedGradients baseline='auto' starts from a zero embedding because "
                        + ("this model's embedding class is scaled (e.g. Gemma) and always starts from zero"
                           if _force_zero
                           else "the model config has no valid pad, eos or bos token")
                        + ". From a zero start the attributions may not add up to f(input) - f(baseline); "
                        "pass baseline=<token id> or check the sum. See docs/methods/integrated-gradients.md.",
                        RuntimeWarning, stacklevel=2)
                baseline_data = torch.zeros_like(input_data)
                baseline_desc, baseline_source = "zero_embedding", "zero"
            else:
                baseline_ids = torch.full_like(input_ids, token_id)
                baseline_data = target_tensor(baseline_ids)
                baseline_desc = f"token_id={token_id}"

        # Check once whether this model accepts use_cache — avoids repeated
        # inspect.signature calls inside the n_steps loop.
        import inspect as _inspect
        _model_accepts_use_cache = False
        if not is_leaf_input:
            try:
                _fwd_sig = _inspect.signature(model.forward)
                _model_accepts_use_cache = 'use_cache' in _fwd_sig.parameters
            except (ValueError, TypeError):
                pass

        # Freeze argmax-type targets. MaxLogitTarget and LogProbTarget without a token_id pick the top output of
        # whatever input they see. IG's in-between inputs predict other words (near the start point the model's top
        # word is e.g. "!" or "("), so re-picking the target at every step would explain a different output at each
        # step, and the attributions would not add up to f(input) - f(baseline) for the predicted word. The target
        # is therefore fixed to the prediction on the real input before the loop. config["freeze_target"] = False
        # re-picks it at every step instead.
        frozen_meta = {}

        def scalar_fn(lg):
            return target_spec.compute_scalar(lg, {"batch_idx": 0})

        freeze = self.config.get("freeze_target", True) if self.config else True
        from interpsuite.core.target import LogProbTarget, MaxLogitTarget
        if freeze and (isinstance(target_spec, MaxLogitTarget)
                       or (isinstance(target_spec, LogProbTarget) and target_spec.token_id is None)):
            from interpsuite.core.methods.perturbation import frozen_scalar_target
            ref_inputs = device_inputs.copy()
            if is_leaf_input:
                ref_inputs[leaf_key] = input_data.detach()
            else:
                ref_inputs["inputs_embeds"] = input_data.detach()
                ref_inputs.pop("input_ids", None)
                if _model_accepts_use_cache:
                    ref_inputs["use_cache"] = False
            with torch.no_grad():
                out0 = self._forward_with_embeds_support(model, ref_inputs, is_leaf_input)
            logits0 = out0.logits if hasattr(out0, "logits") else out0
            frozen_fn, frozen_meta = frozen_scalar_target(target_spec, logits0, "IntegratedGradients")

            def scalar_fn(lg):
                return frozen_fn(lg, 0)

        # Initialize Accumulator. Always float32: a bfloat16 / float16 sum of n_steps gradients loses most of
        # its digits once the running sum is a few hundred times larger than one step (bfloat16 keeps ~3
        # significant digits), so the attributions would not add up to f(input) - f(baseline).
        integrated_grads = torch.zeros_like(input_data, dtype=torch.float32)
        
        # Layer-wise analysis setup
        layer_modules = []
        layer_hooks = []
        layer_integrated_grads = {}
        
        if self.return_layer_wise:
            layer_hooks = self._register_layer_hooks(model, layer_modules)
        
        # Loop
        for step in range(self.n_steps):
            alpha = (step + 1) / self.n_steps
            
            # Interpolate
            # I = B + alpha * (In - B)
            interpolated = baseline_data + alpha * (input_data - baseline_data)
            interpolated = interpolated.detach().requires_grad_(True)
            
            # Forward with Interpolated
            # For Vision: inputs['pixel_values'] = interpolated
            # For Text: inputs['inputs_embeds'] = interpolated AND remove 'input_ids'
            
            step_inputs = device_inputs.copy()
            if is_leaf_input:
                step_inputs[leaf_key] = interpolated
            else:
                step_inputs["inputs_embeds"] = interpolated
                if "input_ids" in step_inputs:
                    del step_inputs["input_ids"]
                # Disable KV cache — prevents VRAM waste across n_steps forward passes.
                # (use_cache=True allocates KV tensors each step that are never reused)
                if _model_accepts_use_cache:
                    step_inputs['use_cache'] = False
            
            # Predict
            # For multimodal models (e.g. Gemma3ForConditionalGeneration),
            # the top-level forward() may not handle inputs_embeds correctly
            # for text-only inference. Route through the text backbone directly.
            outputs = self._forward_with_embeds_support(model, step_inputs, is_leaf_input)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs
            
            # Target (argmax-type targets frozen to the real input's prediction, see above)
            target_scalar = scalar_fn(logits)

            # Backward - use .backward() to populate .grad attributes
            target_scalar.backward(retain_graph=False)
            
            # Collect input gradient
            if interpolated.grad is not None:
                integrated_grads += interpolated.grad.detach().float()
                interpolated.grad = None  # Clear for next iteration
            
            # Accumulate layer-wise gradients from .grad attribute
            if self.return_layer_wise:
                for layer_name, layer_module in layer_modules:
                    if '_ig_output' in layer_module.__dict__:
                        layer_output = layer_module.__dict__['_ig_output']
                        
                        if isinstance(layer_output, torch.Tensor) and (layer_output.is_leaf or layer_output.retains_grad) and layer_output.grad is not None:
                            if layer_name not in layer_integrated_grads:
                                layer_integrated_grads[layer_name] = torch.zeros_like(layer_output,
                                                                                      dtype=torch.float32)
                            layer_integrated_grads[layer_name] += layer_output.grad.detach().float()
                            # Clear gradient for next iteration
                            layer_output.grad = None
            
        # Remove hooks
        for hook in layer_hooks:
            hook.remove()
        
        # Average
        avg_grads = integrated_grads / self.n_steps
        
        # Attribution = (Input - Baseline) * IntegratedGradient
        attributions = (input_data.float() - baseline_data.float()) * avg_grads
        
        # Detach to remove from computation graph
        attributions = attributions.detach()
        
        # Reduce for Text
        if not is_leaf_input and attributions.ndim == 3:
             attributions = attributions.sum(dim=-1)
        
        # Compute layer-wise attributions
        layer_wise_relevance = {}
        layer_wise_neuron_relevance = {}  # Full neuron-level detail for pruning
        layer_wise_raw_relevance = {}  # Store raw integrated gradients
        metadata = {"n_steps": self.n_steps, "baseline": baseline_desc, **frozen_meta}
        if not is_leaf_input:
            metadata["baseline_source"] = baseline_source
        
        if self.return_layer_wise and layer_integrated_grads:
            # Build layer type map
            layer_type_map = {}
            for layer_name, layer_module in layer_modules:
                layer_type_map[layer_name] = type(layer_module).__name__
            
            # Re-register hooks to capture layer outputs
            temp_layer_modules = []
            temp_hooks = self._register_layer_hooks(model, temp_layer_modules, verbose=False)
            
            # Get input layer outputs with actual input
            input_layer_outputs = {}
            step_inputs_input = device_inputs.copy()
            if is_leaf_input:
                step_inputs_input[leaf_key] = input_data
            else:
                step_inputs_input["inputs_embeds"] = input_data
                if "input_ids" in step_inputs_input:
                    del step_inputs_input["input_ids"]
            
            with torch.no_grad():
                _ = self._forward_with_embeds_support(model, step_inputs_input, is_leaf_input)
                for layer_name, layer_module in temp_layer_modules:
                    if '_ig_output' in layer_module.__dict__:
                        input_layer_outputs[layer_name] = layer_module.__dict__['_ig_output'].detach()
            
            # Get baseline layer outputs
            baseline_layer_outputs = {}
            step_inputs_baseline = device_inputs.copy()
            if is_leaf_input:
                step_inputs_baseline[leaf_key] = baseline_data
            else:
                step_inputs_baseline["inputs_embeds"] = baseline_data
                if "input_ids" in step_inputs_baseline: 
                    del step_inputs_baseline["input_ids"]
            
            # Forward pass with baseline to capture layer outputs
            with torch.no_grad():
                _ = self._forward_with_embeds_support(model, step_inputs_baseline, is_leaf_input)
                for layer_name, layer_module in temp_layer_modules:
                    if '_ig_output' in layer_module.__dict__:
                        baseline_layer_outputs[layer_name] = layer_module.__dict__['_ig_output'].detach()
            
            # Remove temporary hooks
            for hook in temp_hooks:
                hook.remove()
            
            # Compute layer attributions
            # Formula: (output - baseline) × avg_integrated_gradient
            # Store THREE formats (matching LRP structure):
            # 1. layer_wise_relevance: Full neuron-level contribution
            # 2. layer_wise_neuron_relevance: Same as above (for API consistency)
            # 3. layer_wise_raw_relevance: Averaged integrated gradients
            layer_conservation_info = {}
            
            for layer_name in layer_integrated_grads:
                avg_layer_grads = layer_integrated_grads[layer_name] / self.n_steps
                
                if layer_name in input_layer_outputs and layer_name in baseline_layer_outputs:
                    layer_output = input_layer_outputs[layer_name]
                    layer_baseline = baseline_layer_outputs[layer_name]
                    
                    # IG formula: (x - x') × integrated_gradient
                    # integrated_gradient is already averaged
                    layer_diff = layer_output - layer_baseline
                    contribution = (layer_diff * avg_layer_grads).float().detach()
                    
                    # Format 1 & 2: Full neuron-level contribution (for pruning and analysis)
                    # Keep ALL dimensions: [batch, seq_len, hidden_dim] or [batch, channels, H, W]
                    # This preserves per-neuron/per-filter information needed for pruning
                    layer_wise_relevance[layer_name] = contribution
                    layer_wise_neuron_relevance[layer_name] = contribution
                    
                    # Format 3: Raw averaged integrated gradients (for reference)
                    layer_wise_raw_relevance[layer_name] = avg_layer_grads.float().detach()
                    
                    # Store statistics (using absolute sum for ranking)
                    layer_conservation_info[layer_name] = {
                        'shape': list(contribution.shape),
                        'total': contribution.abs().sum().item(),  # Use absolute for ranking
                        'mean': contribution.mean().item(),
                        'std': contribution.std().item(),
                        'neuron_count': contribution.shape[-1] if contribution.dim() >= 2 else 1,
                    }

            # Manually add embed_tokens contribution for text models.
            # embed_tokens is called BEFORE hooks are registered, so its hook never fires.
            # The IG formula for embed_tokens is (input_data - baseline_data) * avg_grads
            # which is already computed — this is the full 3D contribution before reduction.
            if not is_leaf_input:  # text model (not vision)
                embed_contribution_ig = ((input_data - baseline_data) * avg_grads).float().detach()
                for _embed_name, _embed_module in model.named_modules():
                    if (isinstance(_embed_module, torch.nn.Embedding) and
                            len(list(_embed_module.children())) == 0 and
                            _embed_name not in layer_wise_neuron_relevance):
                        layer_wise_relevance[_embed_name] = embed_contribution_ig
                        layer_wise_neuron_relevance[_embed_name] = embed_contribution_ig
                        layer_wise_raw_relevance[_embed_name] = avg_grads.float().detach()
                        layer_type_map[_embed_name] = 'Embedding'
                        layer_conservation_info[_embed_name] = {
                            'shape': list(embed_contribution_ig.shape),
                            'total': embed_contribution_ig.abs().sum().item(),
                            'mean': embed_contribution_ig.mean().item(),
                            'std': embed_contribution_ig.std().item(),
                            'neuron_count': embed_contribution_ig.shape[-1] if embed_contribution_ig.dim() >= 2 else 1,
                        }
                        break

            # Apply filtering if specified
            if layer_wise_relevance:
                layers_list = self.config.get("layer_wise_layers") if self.config else None
                pattern = self.config.get("layer_wise_pattern") if self.config else None
                if layers_list is not None or pattern is not None:
                    layer_wise_relevance = filter_layer_wise(layer_wise_relevance, layers_list, pattern)
                    layer_wise_neuron_relevance = filter_layer_wise(layer_wise_neuron_relevance, layers_list, pattern)
                    layer_wise_raw_relevance = filter_layer_wise(layer_wise_raw_relevance, layers_list, pattern)
                    
                    # Update metadata with filtered data
                    metadata['layer_wise_relevance'] = layer_wise_relevance
                    metadata['layer_wise_neuron_relevance'] = layer_wise_neuron_relevance
                    metadata['layer_wise_raw_relevance'] = layer_wise_raw_relevance
                    metadata['num_layers'] = len(layer_wise_relevance)
                    metadata['layer_conservation_info'] = layer_conservation_info
                    
                    # Recount layer types from the canonical hook registry.
                    # This keeps counts consistent across methods even when some
                    # layers do not expose gradients/relevance tensors.
                    linear_count = sum(
                        1 for type_name in layer_type_map.values()
                        if type_name in ['Linear', 'Conv1d', 'Conv1D', 'Conv2d', 'Conv3d', 'Embedding']
                    )
                    all_layers_count = len(layer_type_map)
                    
                    metadata['linear_layers'] = linear_count
                    metadata['all_layers'] = all_layers_count
                else:
                    # No filtering - store all data
                    metadata['layer_wise_relevance'] = layer_wise_relevance
                    metadata['layer_wise_neuron_relevance'] = layer_wise_neuron_relevance
                    metadata['layer_wise_raw_relevance'] = layer_wise_raw_relevance
                    metadata['layer_conservation_info'] = layer_conservation_info
                    metadata['num_layers'] = len(layer_wise_relevance)
                    
                    # Count layer types from canonical hook registry
                    linear_count = sum(
                        1 for type_name in layer_type_map.values()
                        if type_name in ['Linear', 'Conv1d', 'Conv1D', 'Conv2d', 'Conv3d', 'Embedding']
                    )
                    all_layers_count = len(layer_type_map)
                    
                    metadata['linear_layers'] = linear_count
                    metadata['all_layers'] = all_layers_count
                
                # Store layer type map
                metadata['layer_type_map'] = layer_type_map
                
                # Compute sum of layer relevances for conservation check
                metadata['sum_layer_relevances'] = sum(info['total'] for info in layer_conservation_info.values())
                
                # Add interpretation note
                metadata['interpretation_note'] = (
                    "Layer-wise data provides THREE formats:\n"
                    "1. 'layer_wise_relevance': Full neuron-level contribution (for analysis)\n"
                    "2. 'layer_wise_neuron_relevance': Same as above (for API consistency with LRP)\n"
                    "3. 'layer_wise_raw_relevance': Averaged integrated gradients (for reference)\n\n"
                    f"Linear/Conv/Embedding layers: {linear_count}\n"
                    f"All tracked layers: {all_layers_count}\n\n"
                    "Statistics interpretation:\n"
                    "- 'total': Sum of absolute contributions over ALL dimensions\n"
                    "  (measures total gradient flow through the layer)\n"
                    "- IG measures integrated gradients through entire layer (all neurons)\n"
                    "- LRP measures position-wise relevance (sums over neurons first)\n"
                    "- Both approaches are valid for their respective methods\n\n"
                    "Access methods:\n"
                    "- raw.get_neuron_scores() for per-neuron importance\n"
                    "- raw.get_layer_scores() for per-layer importance\n"
                    "- raw.metadata['layer_wise_neuron_relevance'] for full neuron-level data\n\n"
                    f"IG computes: (output - baseline) × averaged_gradient_along_path\n"
                    f"Integrated over {self.n_steps} steps from baseline to input."
                )
             
        return RawOutput(
            values=attributions,
            method_name=self.name,
            target_scalar_value=target_scalar.item(), # Last step scalar
            metadata=metadata
        )
    
    def _register_layer_hooks(self, model: nn.Module, layer_modules: List, verbose: bool = True):
        """
        Register forward hooks on ALL leaf modules in the model.
        
        UNIVERSAL COMPATIBILITY: Works with ANY PyTorch model by hooking all leaf modules.
        Tested with: BERT, GPT-2, LLaMA, Gemma, Qwen, ViT, VGG, ResNet, EfficientNet.
        
        This provides comprehensive coverage for:
        - Analysis: Full relevance flow through the network (all layer types)
        - Pruning: Filter for weight-bearing layers (Linear, Conv, Embedding)
        - Quantization: All layers including activations (ReLU, GELU, etc.)
        
        Captures ALL layer types:
        - Weight-bearing: Linear, Conv*, Embedding
        - Activations: ReLU, GELU, Tanh, Sigmoid, etc.
        - Pooling: MaxPool, AvgPool, AdaptiveAvgPool
        - Normalization: LayerNorm, BatchNorm, RMSNorm
        - Dropout: Dropout, Dropout2d
        - Other: Flatten, Softmax, etc.
        
        Args:
            model: PyTorch model
            layer_modules: List to store (layer_name, module) tuples for later access
            
        Returns:
            List of hook handles
        """
        hooks = []
        
        # Hook function to capture activations
        def hook_hidden_activation(module, input, output):
            """Hook to save activation and enable gradient retention."""
            # Handle different output types
            if isinstance(output, tuple):
                # For layers that return (output, extra_info)
                hidden_states = output[0]
            else:
                hidden_states = output
            
            # Skip if output is not a tensor (some layers return None or other types)
            if not isinstance(hidden_states, torch.Tensor):
                return
            
            # CRITICAL: Store on module using __dict__ to avoid PyTorch's __setattr__
            # This prevents PyTorch from trying to register it as a submodule
            module.__dict__['_ig_output'] = hidden_states
            
            # Ensure gradient is saved after backward pass
            if hidden_states.requires_grad:
                hidden_states.retain_grad()
        
        # Hook ALL leaf modules in the model
        # This is UNIVERSAL - works with any PyTorch model structure
        for name, module in model.named_modules():
            # Only hook leaf modules (no children)
            # Leaf modules are the actual computation units (Linear, Conv, ReLU, etc.)
            # Container modules (Sequential, ModuleList, BertLayer, etc.) are skipped
            if len(list(module.children())) == 0:
                hooks.append(module.register_forward_hook(hook_hidden_activation))
                layer_modules.append((name, module))
        
        # Log registration info once (similar to LRP). Routed through the
        # ``interpsuite`` logger — silent unless the user calls
        # interpsuite.configure_logging().
        if verbose and layer_modules and not self._layer_hook_summary_printed:
            # Group by type for summary
            type_counts = {}
            for name, module in layer_modules:
                type_name = type(module).__name__
                type_counts[type_name] = type_counts.get(type_name, 0) + 1

            # Identify model architecture
            model_name = type(model).__name__
            if any(x in model_name.lower() for x in ['bert', 'roberta', 'distilbert']):
                arch = "BERT-family"
            elif any(x in model_name.lower() for x in ['gpt', 'gpt2']):
                arch = "GPT-family"
            elif any(x in model_name.lower() for x in ['llama', 'mistral', 'gemma']):
                arch = "LLaMA-family"
            elif any(x in model_name.lower() for x in ['qwen']):
                arch = "Qwen-family"
            elif any(x in model_name.lower() for x in ['vgg']):
                arch = "VGG"
            elif any(x in model_name.lower() for x in ['resnet']):
                arch = "ResNet"
            elif any(x in model_name.lower() for x in ['vit', 'vision']):
                arch = "ViT"
            else:
                arch = "Custom"

            logger.info("Gradient: registered hooks on %d layers for layer-wise relevance "
                        "(%s; types=%s). Tracking ALL layers — filter for pruning-relevant "
                        "ones with get_neuron_scores().",
                        len(layer_modules), arch, dict(sorted(type_counts.items())))
            self._layer_hook_summary_printed = True

        return hooks

