"""
LRP Backend implementations for different model architectures.

This module provides:
1. Architecture detection (transformer vs CNN)
2. LXT backend for transformers (BERT, GPT-2, Qwen, LLaMA, ViT)
3. Zennit backend for CNNs (VGG, ResNet, EfficientNet)
"""

import contextlib
import logging
import warnings
import sys
import torch
import torch.nn as nn
from typing import Dict, Any, Optional, Tuple, List
from enum import Enum

from interpsuite.core.layer_discovery import get_attribution_layers
from interpsuite.core.layer_utils import get_module_path, filter_layer_wise

logger = logging.getLogger(__name__)



def _lxt_import_failure_reason(exc: BaseException) -> str:
    """Why ``lxt`` could not be imported: not installed, or installed and broken by the installed transformers."""
    import importlib.metadata as metadata
    try:
        lxt_version = metadata.version("lxt")
    except metadata.PackageNotFoundError:
        return "LXT library is required for transformer LRP. Install with: pip install lxt==2.1.0"
    try:
        transformers_version = metadata.version("transformers")
    except metadata.PackageNotFoundError:
        transformers_version = "unknown"
    return (f"LXT {lxt_version} is installed but could not be imported with transformers {transformers_version} "
            f"({type(exc).__name__}: {exc}). LXT 2.1.0 works with transformers 4.52 to 4.x and fails with "
            "transformers 5 and above; install transformers==4.52.3 for LRP on transformer models. The other "
            "methods do not need LXT.")

class ArchitectureType(Enum):
    """Model architecture types supported by LRP backends."""
    TRANSFORMER = "transformer"
    CNN = "cnn"
    UNKNOWN = "unknown"


class ArchitectureDetector:
    """
    Detects model architecture type (transformer vs CNN) by inspecting module structure.
    
    Detection heuristics:
    - Transformer: Contains attention layers (MultiheadAttention, *Attention modules)
    - CNN: Contains Conv2d layers without attention
    - Unknown: Neither pattern detected clearly
    """
    
    @staticmethod
    def detect(model: nn.Module) -> ArchitectureType:
        """
        Detect architecture type by inspecting model modules.
        
        Args:
            model: PyTorch model to inspect
            
        Returns:
            ArchitectureType enum value
        """
        has_attention = False
        has_conv2d = False
        has_linear = False
        
        for name, module in model.named_modules():
            module_type = type(module).__name__
            
            # Check for attention layers (transformer indicator)
            if 'Attention' in module_type or 'attention' in name.lower():
                has_attention = True
            
            # Check for Conv2d (CNN indicator)
            if isinstance(module, nn.Conv2d):
                has_conv2d = True
            
            # Check for Linear layers
            if isinstance(module, nn.Linear):
                has_linear = True
        
        # Decision logic
        if has_attention:
            return ArchitectureType.TRANSFORMER
        elif has_conv2d and not has_attention:
            return ArchitectureType.CNN
        elif has_linear and not has_conv2d and not has_attention:
            # Pure MLP - treat as transformer for LXT (uses linear layers)
            return ArchitectureType.TRANSFORMER
        else:
            return ArchitectureType.UNKNOWN


class LXTBackend:
    """
    LXT backend for transformer models using AttnLRP rules.
    
    Supports: BERT, GPT-2, Qwen 2/3, LLaMA, Gemma, ViT
    
    LXT applies LRP rules specifically designed for transformers:
    - Uniform rule for attention matrix multiplications
    - Identity rule for non-linearities (GELU, RMSNorm, LayerNorm)
    - Stop gradient for normalization variance
    
    The final relevance is computed as Input×Gradient, but the gradients
    are modified by the monkey patch to follow LRP rules.
    """
    
    def __init__(self, model: nn.Module, config: Optional[Dict[str, Any]] = None):
        """
        Initialize LXT backend.
        
        Args:
            model: Transformer model to explain
            config: Optional configuration dict with:
                - pre_patched: If True, assumes module is already patched (default: False)
        """
        self.model = model
        self.config = config or {}
        # Check if module is already patched
        self.is_patched = self.config.get('pre_patched', False)
        # Set by patch_model() when LXT has no patch_map for this architecture
        self._use_generic_fallback = False
        # Set by _get_model_module() when LXT has no rules for the architecture's own
        # attention/activation code and only the global LayerNorm rule can be applied.
        self._partial_rules = None
        self._partial_note = None     # which layers get plain gradients when _partial_rules is set
        # Bookkeeping so unpatch() can undo exactly what patch_model() changed.
        # LXT patches classes and modules (e.g. torch.nn.LayerNorm.forward) for the whole
        # Python process; left in place, it silently changes every later gradient method.
        self._patch_snapshot = None   # [(patched class/module, its original attributes)]
        self._rebound = []            # [(submodule, original class)] see _rebind_existing_modules
        self._skipped_rules = []      # rule-carrying classes LXT's copy could not replace (see _forward_compatible)
        self._owns_patch = False
        # Avoid printing identical hook summaries on every sequential step.
        self._layer_hook_summary_printed = False
        
    def patch_model(self) -> None:
        """
        Apply LXT monkey patch to the model.

        Supports all major transformer families via family-routing heuristics.
        For architectures not covered by LXT, falls back to standard
        Input×Gradient (no LRP rule correction) — labelled transparently.
        """
        if self.is_patched:
            return

        try:
            from lxt.efficient import monkey_patch
        except ImportError as exc:
            raise ImportError(_lxt_import_failure_reason(exc)) from exc

        model_module, patch_map_override = self._get_model_module()

        if model_module is None:
            # Unknown architecture — record that we'll use generic Input×Gradient
            import warnings
            warnings.warn(
                f"LXT does not have a patch map for model type "
                f"'{type(self.model).__name__}'. Falling back to generic "
                "Input×Gradient (no LRP rule correction). "
                "Results are labelled 'backend: generic_input_x_grad'.",
                RuntimeWarning,
                stacklevel=3,
            )
            self._use_generic_fallback = True
            self.is_patched = True   # prevent re-entry
            return

        try:
            patch_map = patch_map_override
            if patch_map is None:
                from lxt.efficient.models import get_default_map
                patch_map = get_default_map(model_module)
            # Record everything LXT is about to change, so unpatch() can restore it.
            self._patch_snapshot = [(target, self._public_attrs(target)) for target in patch_map]
            monkey_patch(model_module, patch_map=patch_map,
                         verbose=self.config.get('verbose', False))
            self._rebind_existing_modules(patch_map)
            self._owns_patch = True
        except Exception as exc:
            import warnings
            self._restore_snapshot()
            warnings.warn(
                f"LXT monkey_patch failed for '{type(self.model).__name__}': {exc}. "
                "Falling back to generic Input×Gradient.",
                RuntimeWarning,
                stacklevel=3,
            )
            self._use_generic_fallback = True

        if self._partial_rules and not self._use_generic_fallback:
            import warnings
            several = " and " in self._partial_rules
            warnings.warn(
                f"LXT has no AttnLRP rules for all of '{type(self.model).__name__}': only the "
                f"{self._partial_rules} rule{'s are' if several else ' is'} applied; "
                f"{self._partial_note or 'attention and activation layers use plain gradients'}. "
                "Results are labelled backend='lxt_partial'.",
                RuntimeWarning,
                stacklevel=3,
            )
        if self._skipped_rules and not self._use_generic_fallback:
            import warnings
            warnings.warn(
                f"LXT's copy of {', '.join(self._skipped_rules)} was written for an older transformers (its "
                "forward() does not accept the arguments the installed transformers passes), so only the "
                "LayerNorm rule is applied; attention and activation layers use plain gradients. Results are "
                "labelled backend='lxt_partial'. For the full rules, use a transformers version that matches "
                "LXT's copy of this model.",
                RuntimeWarning,
                stacklevel=3,
            )

        self.is_patched = True

    # ------------------------------------------------------------------ undo support
    _LXT_RULE_NAMES = ("divide_gradient", "identity_rule_implicit", "stop_gradient")

    @staticmethod
    def _public_attrs(obj) -> Dict[str, Any]:
        return {k: v for k, v in vars(obj).items() if not (k.startswith('__') and k.endswith('__'))}

    def _rebind_existing_modules(self, patch_map) -> None:
        """
        Make an already-built model use LXT's rule-carrying classes.

        For some families (BERT) LXT does not patch methods in place; it copies new classes
        into the transformers module (``replace_module``). A model built *before* that keeps
        its old classes, so its attention/activation rules would silently be missing. LXT's
        docs therefore say "patch, then load". InterpSuite patches lazily (the user has already
        loaded the model), so point each existing submodule at the replacement class, but only
        where that class actually applies an LRP rule in its forward pass.

        All or nothing: if any of those classes does not fit the installed transformers (see
        _forward_compatible), none is swapped in and only LXT's LayerNorm rule applies. Measured on a
        12-layer BERT fine-tuned on SST-2 (5 sentences), the relevances summed to -0.15 to +1.6 times
        the logit with all of LXT's rules (transformers 4.53.3), -10 to +14 times with the LayerNorm
        rule alone (4.57.6), and -21 to +5 times with the activation rules but not the attention rule.
        That mix is no closer to the full rules and is not a documented LRP variant, so it is not used.
        """
        import types
        self._skipped_rules = []
        patched_modules = [t for t in patch_map if isinstance(t, types.ModuleType)]
        if not patched_modules:
            return
        swaps = []
        for sub in self.model.modules():
            cls = type(sub)
            home = sys.modules.get(cls.__module__)
            if home is None or not any(home is m for m in patched_modules):
                continue
            new_cls = getattr(home, cls.__name__, None)
            if not (isinstance(new_cls, type) and new_cls is not cls and issubclass(new_cls, nn.Module)):
                continue
            names = getattr(getattr(new_cls.forward, '__code__', None), 'co_names', ())
            if any(rule in names for rule in self._LXT_RULE_NAMES):
                swaps.append((sub, cls, new_cls))
        self._skipped_rules = sorted({cls.__name__ for _, cls, new_cls in swaps
                                      if not self._forward_compatible(cls, new_cls)})
        if self._skipped_rules:
            return
        for sub, cls, new_cls in swaps:
            self._rebound.append((sub, cls))
            sub.__class__ = new_cls

    @staticmethod
    def _forward_compatible(old_cls, new_cls) -> bool:
        """
        Can LXT's replacement class stand in for the class the model was built with? LXT's BERT classes are
        copies of an older transformers. Newer transformers call them with keywords the copies do not know
        (BERT's ``past_key_value`` became ``past_key_values``), which would crash every forward pass, so such
        a class is left as it is.
        """
        import inspect
        try:
            old = inspect.signature(old_cls.forward).parameters
            new = inspect.signature(new_cls.forward).parameters
        except (TypeError, ValueError):
            return True
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in new.values()):
            return True
        named = {n for n, p in old.items()
                 if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)}
        return named <= set(new)

    def _restore_snapshot(self) -> None:
        missing = object()
        for target, saved in reversed(self._patch_snapshot or []):
            current = vars(target)
            for k in [k for k in list(current)
                      if not (k.startswith('__') and k.endswith('__')) and k not in saved]:
                try:
                    delattr(target, k)
                except (AttributeError, TypeError):
                    pass
            for k, v in saved.items():
                if current.get(k, missing) is not v:
                    setattr(target, k, v)
        self._patch_snapshot = None

    def unpatch(self) -> None:
        """
        Undo patch_model(): restore the original torch / transformers code and model classes.

        Without this, LXT's rules stay active for the rest of the Python process and change the
        results of any gradient method (IG, Saliency, Gradient x Input) run afterwards.
        Does nothing for a pre-patched setup (``pre_patched=True``) or the generic fallback.
        """
        if not self._owns_patch:
            return
        for sub, cls in reversed(self._rebound):
            sub.__class__ = cls
        self._rebound = []
        self._restore_snapshot()
        self._owns_patch = False
        self.is_patched = False
    
    def _get_model_module(self):
        """
        Get the appropriate transformers modeling module for monkey patching.

        Covers all major transformer families:
          LXT efficient (DEFAULT_MAP): BERT, GPT-2, LLaMA, Gemma 3, Qwen 2/3, ViT
          LLaMA's rules applied to the model's own classes: Mistral; Mixtral (RMSNorm and attention only)
          LayerNorm rule only (labelled 'lxt_partial'): RoBERTa, DeBERTa, DistilBERT, GPT-Neo, GPT-NeoX, OPT,
            Falcon, Phi-1 / Phi-2, Hugging Face ViT / DeiT / Swin
          Explicit LXT support: Phi-3 (if lxt.efficient.models.phi3 exists)
          No rules (generic Input x Gradient, labelled): Gemma 1 / 2, Qwen-MoE / Qwen3.5, anything else
        Rules are only claimed for classes the model is actually built from: patching another family's module
        changes nothing in this model, and the result would be plain Gradient x Input labelled as full LRP.

        Returns:
            (module, patch_map_override | None).  patch_map_override is None
            when LXT's DEFAULT_MAP should be used; non-None for family
            re-mappings (Mistral→LLaMA-style patches, etc.).
            Returns (None, None) if architecture is unrecognised → caller uses
            generic Input×Gradient fallback.
        """
        # Unwrap DataParallel / custom wrappers
        if hasattr(self.model, 'module'):
            model = self.model.module
        else:
            model = self.model
        if hasattr(model, 'bert'):
            model = model.bert
        # Unwrap _AutoWrapper (pruning_integration) and similar single-model wrappers:
        # if the wrapper has self.model and that inner model has a .config (HF model),
        # unwrap one level so LXT sees the actual architecture type.
        if (hasattr(model, 'model') and
                hasattr(model.model, 'config') and
                not hasattr(model, 'config')):
            model = model.model

        model_type = type(model).__name__.lower()
        homes = {type(m).__module__ for m in model.modules()}   # where the model's own classes live
        self._partial_rules, self._partial_note = None, None

        # ------------------------------------------------------------------ BERT family
        if any(k in model_type for k in ('bert', 'roberta', 'deberta', 'electra', 'albert')):
            from transformers.models.bert import modeling_bert
            if any(type(m).__module__ == modeling_bert.__name__ for m in model.modules()):
                return modeling_bert, None   # real BERT: full AttnLRP rules
            # RoBERTa / DistilBERT / DeBERTa / ELECTRA / ALBERT define their OWN attention and MLP
            # classes, which LXT has no rules for (patching modeling_bert never touches them).
            # Only LXT's global LayerNorm rule applies, so the result is labelled 'lxt_partial'.
            self._partial_rules = "LayerNorm"
            own_module = sys.modules.get(type(model).__module__, modeling_bert)
            return own_module, self._build_bert_style_patch_map(own_module)

        # ------------------------------------------------------------------ GPT-2 / GPT-Neo / OPT
        elif 'gpt2' in model_type:
            from transformers.models.gpt2 import modeling_gpt2
            return modeling_gpt2, None
        elif any(k in model_type for k in ('gptneo', 'gpt_neo', 'gptneox', 'gpt_neox', 'opt')):
            # GPT-Neo / GPT-NeoX / OPT: LXT has no rules for their own attention and MLP classes. Only the global
            # LayerNorm (and Dropout) patch reaches them, so the result is labelled 'lxt_partial', not 'lxt'.
            return self._layernorm_only(model)

        # ------------------------------------------------------------------ LLaMA family
        elif 'llama' in model_type:
            from transformers.models.llama import modeling_llama
            return modeling_llama, None
        elif 'mixtral' in model_type:
            # Mixtral's classes live in modeling_mixtral (patching modeling_mistral, as before, touched none of
            # them). Its RMSNorm and attention match LLaMA's, so LLaMA's rules are applied there; LXT has no rule
            # for the mixture-of-experts block, whose experts keep plain gradients: labelled 'lxt_partial'.
            import importlib
            name = 'transformers.models.mixtral.modeling_mixtral'
            if name not in homes:
                return None, None
            module = importlib.import_module(name)
            patch_map = self._build_llama_style_patch_map(module, 'Mixtral')
            if patch_map is None:
                return None, None
            self._partial_rules = "RMSNorm and attention"
            self._partial_note = "the mixture-of-experts layers use plain gradients"
            return module, patch_map
        elif 'mistral' in model_type:
            # Mistral shares LLaMA's RMSNorm + gated-MLP + attention structure
            import importlib
            name = 'transformers.models.mistral.modeling_mistral'
            if name not in homes:
                return None, None
            module = importlib.import_module(name)
            return module, self._build_llama_style_patch_map(module, 'Mistral')
        elif any(k in model_type for k in ('falcon', 'rw_model')):
            # Falcon uses nn.LayerNorm and a plain (not gated) MLP, so LLaMA's RMSNorm / gated-MLP rules do not fit
            # it (the gated-MLP rule would look for gate_proj and fail on the first forward pass).
            return self._layernorm_only(model)

        # ------------------------------------------------------------------ Gemma family
        elif 'gemma' in model_type:
            # LXT has rules for Gemma 3 only. Gemma 1 / 2 have their own classes, which patching modeling_gemma3
            # does not touch, and their RMSNorm computes x * (1 + weight), so LLaMA's rule does not fit either:
            # labelled generic fallback.
            if 'transformers.models.gemma3.modeling_gemma3' in homes:
                from transformers.models.gemma3 import modeling_gemma3
                return modeling_gemma3, None
            return None, None

        # ------------------------------------------------------------------ Qwen family
        elif 'qwen' in model_type:
            # Patch the module the model's classes actually live in (modeling_qwen2 for Qwen2 / Qwen2.5,
            # modeling_qwen3 for Qwen3). Patching any other module leaves the model's own classes
            # without rules, and the result would be plain Gradient x Input.
            import importlib
            homes = {type(m).__module__ for m in model.modules()}
            for fam in ('qwen3', 'qwen2'):
                module_name = f'transformers.models.{fam}.modeling_{fam}'
                if module_name in homes:
                    return importlib.import_module(module_name), None
            return None, None   # e.g. Qwen-MoE / Qwen3.5: no LXT rules -> labelled generic fallback

        # ------------------------------------------------------------------ Phi family
        elif 'phi' in model_type:
            if 'transformers.models.phi3.modeling_phi3' in homes:
                # Phi-3 / Phi-4: LXT's own rules, if this LXT version ships them
                try:
                    from lxt.efficient.models import phi3 as lxt_phi3
                    from transformers.models.phi3 import modeling_phi3
                    return modeling_phi3, lxt_phi3.attnLRP
                except (ImportError, AttributeError) as exc:
                    logger.debug("LRP: LXT Phi-3 support unavailable (%s); no patch map", exc)
                    return None, None
            # Phi-1 / Phi-2 (modeling_phi): nn.LayerNorm and a plain fc1 / fc2 MLP, not LLaMA's RMSNorm and gated
            # MLP, and not Phi-3's classes either: only the LayerNorm rule applies.
            return self._layernorm_only(model)

        # ------------------------------------------------------------------ Vision Transformers
        elif any(k in model_type for k in ('vit', 'vision', 'swin', 'deit')):
            try:
                from torchvision.models import vision_transformer
            except ImportError:
                return None, None
            # LXT's ViT rules (lxt.efficient.models.vit_torch) are written for torchvision's VisionTransformer: they
            # patch torch.nn.GELU, torch.nn.LayerNorm and torch.nn.MultiheadAttention. Hugging Face ViT / DeiT / Swin
            # use their own attention and GELU classes, so only the LayerNorm rule reaches them: labelled 'lxt_partial'.
            if not isinstance(model, vision_transformer.VisionTransformer):
                self._partial_rules = "LayerNorm"
            return vision_transformer, None

        else:
            return None, None

    def _layernorm_only(self, model):
        """Patch only nn.LayerNorm (and Dropout) for a model LXT has no other rules for; labelled 'lxt_partial'."""
        own_module = sys.modules.get(type(model).__module__)
        patch_map = self._build_bert_style_patch_map(own_module)
        if own_module is None or patch_map is None:
            return None, None
        self._partial_rules = "LayerNorm"
        return own_module, patch_map

    def _build_llama_style_patch_map(self, modeling_module, prefix: str):
        """
        Build a patch_map for LLaMA-family models (Mistral, Falcon, Phi …).
        These share RMSNorm + gated-MLP + causal-attention structure.
        """
        try:
            from functools import partial
            from lxt.efficient.patches import patch_method, patch_attention, dropout_forward
            from lxt.efficient.patches import gated_mlp_forward, rms_norm_forward
            import torch.nn as nn

            patch_map = {nn.Dropout: partial(patch_method, dropout_forward)}

            # RMSNorm
            for cls_name in (f'{prefix}RMSNorm', 'RMSNorm', 'LlamaRMSNorm'):
                cls = getattr(modeling_module, cls_name, None)
                if cls is not None:
                    patch_map[cls] = partial(patch_method, rms_norm_forward)
                    break

            # MLP
            for cls_name in (f'{prefix}MLP', f'{prefix}Mlp', 'MLP', 'LlamaMLP'):
                cls = getattr(modeling_module, cls_name, None)
                if cls is not None:
                    patch_map[cls] = partial(patch_method, gated_mlp_forward)
                    break

            # Attention (module-level patch)
            patch_map[modeling_module] = patch_attention
            return patch_map
        except (ImportError, AttributeError) as exc:
            logger.debug("LRP: could not build LLaMA-style patch map for %s (%s); "
                         "using generic fallback", prefix, exc)
            return None  # will trigger generic fallback

    def _build_bert_style_patch_map(self, modeling_module):
        """Build a patch_map for BERT-family models (LayerNorm + dense FFN)."""
        try:
            from functools import partial
            from lxt.efficient.patches import patch_method, dropout_forward, layer_norm_forward
            import torch.nn as nn

            patch_map = {
                nn.Dropout: partial(patch_method, dropout_forward),
                nn.LayerNorm: partial(patch_method, layer_norm_forward),
            }
            return patch_map
        except (ImportError, AttributeError) as exc:
            logger.debug("LRP: could not build BERT-style patch map (%s); "
                         "using generic fallback", exc)
            return None
    
    def compute_lrp(
        self,
        inputs: Dict[str, torch.Tensor],
        target_spec,
        return_layer_wise: bool = False
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Compute LRP relevance using LXT.
        
        LXT uses Input×Gradient formulation where gradients follow LRP rules.
        The backward pass is initialized with the target logit value (not 1.0).
        
        Args:
            inputs: Model inputs dict (input_ids, attention_mask, etc.)
            target_spec: Target specification (e.g., LogitTarget with class_idx)
            return_layer_wise: If True, return layer-wise contributions (default: False)
            
        Returns:
            Tuple of (relevance tensor, metadata dict)
            If return_layer_wise=True, metadata contains 'layer_wise_relevance' dict
            
        Note on layer-wise contributions:
            Layer-wise values show each layer's CONTRIBUTION (activation × gradient).
            Contributions are independent and can sum to more than the target scalar.
            Use for RELATIVE analysis: which layers contribute most to the prediction.
        """
        if not self.is_patched:
            raise RuntimeError(
                "Model must be patched before computing LRP. "
                "Call patch_model() first."
            )
        
        # CRITICAL FIX: Configure model properly for LXT
        # Force train mode for LXT hooks, but ANNIHILATE dropout
        original_training = self.model.training
        self.model.train()
        
        # Store original dropout values and set to 0
        original_dropouts = {}
        for name, module in self.model.named_modules():
            if isinstance(module, torch.nn.Dropout):
                original_dropouts[name] = module.p
                module.p = 0.0
        
        # CRITICAL: DO NOT enable gradient checkpointing during LRP
        # Gradient checkpointing breaks LRP by:
        # 1. Recomputing activations with micro-floating-point differences
        # 2. Bypassing monkey-patched LXT hooks entirely
        # If memory is an issue, user must reduce batch size or sequence length
        
        # Disable gradients on parameters to save memory
        original_requires_grad = {}
        for name, param in self.model.named_parameters():
            original_requires_grad[name] = param.requires_grad
            param.requires_grad = False
        
        try:
            # Storage for layer modules (for layer-wise relevance)
            layer_modules = []
            hooks = []
            
            # Determine input type and get embeddings
            if 'input_ids' in inputs:
                # Text model - get embeddings from the model
                input_ids = inputs['input_ids']
                
                # Ensure input_ids is on the same device as the model
                model_device = next(self.model.parameters()).device
                input_ids = input_ids.to(model_device)
                
                # Get embedding layer from the model
                if hasattr(self.model, 'get_input_embeddings'):
                    embed_layer = self.model.get_input_embeddings()
                elif hasattr(self.model, 'bert') and hasattr(self.model.bert, 'embeddings'):
                    embed_layer = self.model.bert.embeddings.word_embeddings
                elif hasattr(self.model, 'transformer') and hasattr(self.model.transformer, 'wte'):
                    embed_layer = self.model.transformer.wte
                else:
                    raise RuntimeError(
                        "Could not find embedding layer. Model must have get_input_embeddings() "
                        "or a standard embedding structure."
                    )
                
                input_embeds = embed_layer(input_ids)
                # CRITICAL: Enable gradient tracking on embeddings
                input_embeds = input_embeds.requires_grad_(True)
                
                # Forward pass with embeddings (not input_ids)
                # Ensure all inputs are on the same device
                forward_inputs = {}
                for k, v in inputs.items():
                    if k != 'input_ids':
                        if isinstance(v, torch.Tensor):
                            forward_inputs[k] = v.to(model_device)
                        else:
                            forward_inputs[k] = v
                forward_inputs['inputs_embeds'] = input_embeds
                
                # Register hooks for layer-wise relevance if requested
                if return_layer_wise:
                    hooks = self._register_layer_hooks(layer_modules)
                
            elif 'pixel_values' in inputs:
                # Vision model
                model_device = next(self.model.parameters()).device
                input_embeds = inputs['pixel_values'].to(model_device).clone()
                input_embeds = input_embeds.requires_grad_(True)
                forward_inputs = {'pixel_values': input_embeds}
                
                # Register hooks for layer-wise relevance if requested
                if return_layer_wise:
                    hooks = self._register_layer_hooks(layer_modules)
            else:
                raise ValueError(
                    "Inputs must contain 'input_ids' (text) or 'pixel_values' (vision)"
                )
            
            # Forward pass with use_cache=False (important for LXT on causal LMs).
            # BERT-family models don't accept use_cache, so only set it when the
            # model's forward() actually supports it.
            import inspect as _inspect
            positional = None
            try:
                fwd_sig = _inspect.signature(self.model.forward)
                if 'use_cache' in fwd_sig.parameters:
                    forward_inputs['use_cache'] = False
                # torchvision-style models take the image positionally: forward(x)
                takes_kw = ('pixel_values' in fwd_sig.parameters
                            or any(p.kind == p.VAR_KEYWORD for p in fwd_sig.parameters.values()))
                if 'pixel_values' in forward_inputs and not takes_kw:
                    positional = forward_inputs.pop('pixel_values')
            except (ValueError, TypeError):
                pass
            if positional is not None:
                outputs = self.model(positional, **forward_inputs)
            else:
                outputs = self.model(**forward_inputs)
            
            # Get logits from output
            if hasattr(outputs, 'logits'):
                logits = outputs.logits
            else:
                logits = outputs
            
            # Compute target scalar
            target_scalar = target_spec.compute_scalar(logits, {"batch_idx": 0})
            
            # CRITICAL FIX: Backward pass with the actual target value
            # This is crucial for proper conservation in LXT
            target_scalar.backward()
            
            # Remove hooks
            for hook in hooks:
                hook.remove()
            
            # Check if gradients were computed
            if input_embeds.grad is None:
                raise RuntimeError(
                    "Gradients not computed for input embeddings. "
                    "This may indicate the model patching failed or the computation graph was broken."
                )
            
            # Compute relevance: Input × Gradient (LXT formula)
            # The gradients here follow LRP rules due to the monkey patch
            # CRITICAL: Cast to float32 BEFORE multiplication for higher precision
            # This prevents bfloat16 precision loss during summation
            if 'input_ids' in inputs:
                relevance = (input_embeds.float() * input_embeds.grad.float()).sum(-1).detach()  # [batch, seq_len]
            else:
                # Images: keep [batch, C, H, W] (the projector sums the channels). Summing the last axis, as for
                # token embeddings, would sum over the image WIDTH and return [batch, C, H].
                relevance = (input_embeds.float() * input_embeds.grad.float()).detach()
            
            # Compute layer-wise relevance if requested
            # Store THREE formats for different use cases:
            # 1. Contribution (summed): For analysis and visualization
            # 2. Neuron-level contribution: For pruning (per-neuron importance)
            # 3. Raw gradient: For reference and debugging
            layer_wise_relevance = {}
            layer_wise_neuron_relevance = {}  # NEW: Full neuron detail for pruning
            layer_wise_raw_relevance = {}
            layer_wise_activations = {}  # NEW: Raw activations for quantization
            layer_conservation_info = {}
            
            # Check if raw activations should be stored
            store_activations = self.config.get('store_activations', False)
            
            # Initialize layer type map (will be populated if return_layer_wise=True)
            layer_type_map = {}
            
            if return_layer_wise and layer_modules:
                # Build layer type map
                for layer_name, layer_module in layer_modules:
                    layer_type_map[layer_name] = type(layer_module).__name__
                
                # Collect relevance for each hooked layer
                for layer_name, layer_module in layer_modules:
                    if '_lrp_output' in layer_module.__dict__:
                        layer_output = layer_module.__dict__['_lrp_output']
                        if isinstance(layer_output, torch.Tensor) and (layer_output.is_leaf or layer_output.retains_grad) and layer_output.grad is not None:
                            # CRITICAL FIX: Cast to float32 BEFORE multiplication to prevent bfloat16 precision loss
                            activation = layer_output.float()
                            gradient = layer_output.grad.float()
                            
                            # Compute contribution: Activation × Gradient
                            contribution = (activation * gradient).detach()
                            
                            # Format 1: Contribution summed over last dimension (for analysis)
                            # Shape: [batch, seq_len] or [batch, channels] depending on layer type
                            if contribution.dim() >= 2:
                                layer_rel_summed = contribution.sum(-1)
                            else:
                                layer_rel_summed = contribution
                            layer_wise_relevance[layer_name] = layer_rel_summed
                            
                            # Format 2: Full neuron-level contribution (for pruning)
                            # Keep ALL dimensions: [batch, seq_len, hidden_dim] or [batch, channels, H, W]
                            # This preserves per-neuron/per-filter information needed for pruning
                            layer_wise_neuron_relevance[layer_name] = contribution
                            
                            # Format 3: Raw gradient (for reference)
                            # Keep full tensor for debugging and alternative analyses
                            layer_wise_raw_relevance[layer_name] = gradient.detach()
                            
                            # Format 4: Raw activations (for quantization)
                            # Store actual activation values (not multiplied by gradient)
                            # Use for activation quantization calibration
                            if store_activations:
                                layer_wise_activations[layer_name] = activation.detach()
                            
                            # Store statistics (using summed contribution for summary)
                            layer_conservation_info[layer_name] = {
                                'shape': list(contribution.shape),
                                'total': layer_rel_summed.abs().sum().item(),  # Use absolute for ranking
                                'mean': layer_rel_summed.mean().item(),
                                'std': layer_rel_summed.std(correction=0).item(),
                                'neuron_count': contribution.shape[-1] if contribution.dim() >= 2 else 1,
                            }
                        else:
                            # Diagnostic: a hooked layer produced no gradient.
                            logger.debug("LRP: no gradient for layer %s", layer_name)

            # Manually add embed_tokens contribution for text models.
            # embed_tokens is called BEFORE hooks are registered (input_embeds is
            # computed outside the hooked forward pass), so its hook never fires.
            # We recover it from input_embeds × input_embeds.grad which is already
            # computed for the final token-level relevance — consistent with other layers.
            if return_layer_wise and 'input_ids' in inputs and input_embeds.grad is not None:
                embed_contribution = (input_embeds.float() * input_embeds.grad.float()).detach()
                # Find the embedding layer name in the model
                for _embed_name, _embed_module in self.model.named_modules():
                    if (isinstance(_embed_module, torch.nn.Embedding) and
                            len(list(_embed_module.children())) == 0 and
                            _embed_name not in layer_wise_neuron_relevance):
                        # Only add if not already present (some architectures may hook it)
                        if embed_contribution.dim() >= 2:
                            _embed_rel_summed = embed_contribution.sum(-1)
                        else:
                            _embed_rel_summed = embed_contribution
                        layer_wise_relevance[_embed_name] = _embed_rel_summed
                        layer_wise_neuron_relevance[_embed_name] = embed_contribution
                        layer_wise_raw_relevance[_embed_name] = input_embeds.grad.float().detach()
                        layer_type_map[_embed_name] = 'Embedding'
                        layer_conservation_info[_embed_name] = {
                            'shape': list(embed_contribution.shape),
                            'total': _embed_rel_summed.abs().sum().item(),
                            'mean': _embed_rel_summed.mean().item(),
                            'std': _embed_rel_summed.std().item(),
                            'neuron_count': embed_contribution.shape[-1] if embed_contribution.dim() >= 2 else 1,
                        }
                        break  # only add the first (input) embedding layer

            # Compute conservation error
            # For LXT, conservation means: sum(relevances) ≈ target_scalar
            total_rel_in = relevance.sum().item()
            total_rel_out = target_scalar.item()
            conservation_error = abs(total_rel_in - total_rel_out)
            
            if self._use_generic_fallback:
                backend_label, lrp_rules = 'generic_input_x_grad', 'none'
            elif self._partial_rules:
                backend_label, lrp_rules = 'lxt_partial', f'{self._partial_rules} only'
            elif self._skipped_rules:
                backend_label, lrp_rules = 'lxt_partial', (
                    f"LayerNorm only (LXT's {', '.join(self._skipped_rules)} does not match the installed "
                    "transformers)")
            else:
                backend_label, lrp_rules = 'lxt', 'full'
            metadata = {
                'backend': backend_label,
                'lrp_rules': lrp_rules,
                'architecture': 'transformer',
                'conservation_error': conservation_error,
                'total_relevance_in': total_rel_in,
                'total_relevance_out': total_rel_out,
                'target_scalar_value': total_rel_out,  # CRITICAL: Return backend's target scalar
            }
            
            # Add layer-wise data if computed
            if return_layer_wise:
                metadata['layer_wise_relevance'] = layer_wise_relevance
                metadata['layer_wise_neuron_relevance'] = layer_wise_neuron_relevance
                metadata['layer_wise_raw_relevance'] = layer_wise_raw_relevance
                metadata['layer_conservation_info'] = layer_conservation_info
                metadata['layer_type_map'] = layer_type_map  # Store module types for each layer
                metadata['num_layers'] = len(layer_wise_relevance)
                
                # Add raw activations if requested
                if store_activations and layer_wise_activations:
                    metadata['layer_wise_activations'] = layer_wise_activations
                
                # Compute sum of layer relevances for conservation check
                sum_layer_relevances = sum(rel.sum().item() for rel in layer_wise_relevance.values())
                metadata['sum_layer_relevances'] = sum_layer_relevances
                
                # Count layer types from canonical hook registry.
                # This keeps method-level totals consistent with hook registration.
                linear_count = sum(
                    1 for type_name in layer_type_map.values()
                    if type_name in ['Linear', 'Conv1d', 'Conv1D', 'Conv2d', 'Conv3d', 'Embedding']
                )
                all_layers_count = len(layer_type_map)
                
                metadata['linear_layers'] = linear_count
                metadata['all_layers'] = all_layers_count
            
            # Add layer-wise relevance to metadata if computed (optionally filtered by config)
            if return_layer_wise and layer_wise_relevance:
                layers_list = self.config.get('layer_wise_layers')
                pattern = self.config.get('layer_wise_pattern')
                if layers_list is not None or pattern is not None:
                    layer_wise_relevance = filter_layer_wise(layer_wise_relevance, layers_list, pattern)
                    layer_wise_neuron_relevance = filter_layer_wise(layer_wise_neuron_relevance, layers_list, pattern)
                    layer_wise_raw_relevance = filter_layer_wise(layer_wise_raw_relevance, layers_list, pattern)
                    layer_conservation_info = filter_layer_wise(layer_conservation_info, layers_list, pattern)
                    
                    # Update metadata with filtered data
                    metadata['layer_wise_relevance'] = layer_wise_relevance
                    metadata['layer_wise_neuron_relevance'] = layer_wise_neuron_relevance
                    metadata['layer_wise_raw_relevance'] = layer_wise_raw_relevance
                    metadata['num_layers'] = len(layer_wise_relevance)
                    metadata['layer_conservation_info'] = layer_conservation_info
                    
                    sum_layer_relevances = sum(info['total'] for info in layer_conservation_info.values())
                    metadata['sum_layer_relevances'] = sum_layer_relevances
                    
                    # Recount layer types from canonical hook registry
                    linear_count = sum(
                        1 for type_name in layer_type_map.values()
                        if type_name in ['Linear', 'Conv1d', 'Conv1D', 'Conv2d', 'Conv3d', 'Embedding']
                    )
                    all_layers_count = len(layer_type_map)
                    
                    metadata['linear_layers'] = linear_count
                    metadata['all_layers'] = all_layers_count
                
                metadata['interpretation_note'] = (
                    "Layer-wise data provides THREE formats:\n"
                    "1. 'layer_wise_relevance': Contribution summed over neurons (for analysis)\n"
                    "2. 'layer_wise_neuron_relevance': Full neuron-level contribution (for detailed analysis)\n"
                    "3. 'layer_wise_raw_relevance': Raw gradient values (for reference)\n\n"
                    f"Linear/Conv/Embedding layers: {linear_count}\n"
                    f"All tracked layers: {all_layers_count}\n\n"
                    "Access methods:\n"
                    "- raw.get_neuron_scores() for per-neuron importance\n"
                    "- raw.get_layer_scores() for per-layer importance\n"
                    "- raw.metadata['layer_wise_neuron_relevance'] for full neuron-level data"
                )
            
            return relevance, metadata
            
        finally:
            # Restore original model state
            self.model.train(original_training)
            
            # CRITICAL FIX: Restore original dropout probabilities
            for name, module in self.model.named_modules():
                if isinstance(module, torch.nn.Dropout) and name in original_dropouts:
                    module.p = original_dropouts[name]
            
            # Restore parameter gradients
            for name, param in self.model.named_parameters():
                if name in original_requires_grad:
                    param.requires_grad = original_requires_grad[name]
    
    def _unwrap_to_transformer(self, model):
        """
        Recursively unwrap custom model wrappers to find the actual transformer model.
        
        This handles any arbitrary wrapper by looking for known transformer structures:
        - BERT: has .bert.encoder.layer or .encoder.layer
        - GPT-2: has .transformer.h
        - LLaMA/Gemma: has .model.layers
        - Qwen: has .transformer.h
        
        Strategy:
        1. Check if current model has transformer structure
        2. If not, iterate through all nn.Module attributes
        3. Recursively check each attribute for transformer structure
        4. Return first match found, or original model if none found
        
        This works for any custom wrapper without needing to know wrapper names.
        
        Args:
            model: Potentially wrapped model
            
        Returns:
            Unwrapped transformer model
        """
        # Check if we've already found a transformer structure
        if self._has_transformer_structure(model):
            return model
        
        # Try to unwrap one level by checking all attributes
        # Look for attributes that might be the wrapped model
        for attr_name in dir(model):
            # Skip private/magic attributes
            if attr_name.startswith('_'):
                continue
            
            try:
                attr = getattr(model, attr_name)
                # Check if this attribute is a nn.Module (potential wrapped model)
                # Skip if it's a method/function (check the actual object, not the attribute name)
                if isinstance(attr, torch.nn.Module) and not isinstance(attr, type):
                    # Recursively check if this has transformer structure
                    if self._has_transformer_structure(attr):
                        logger.debug("LRP: unwrapped model — found transformer at .%s", attr_name)
                        return attr
            except (AttributeError, TypeError):
                # Probing arbitrary attributes — skip ones that aren't inspectable.
                continue
        
        # If no transformer structure found in any attribute, return as-is
        # This might mean the model itself IS the transformer (no wrapper)
        return model
    
    def _has_transformer_structure(self, model):
        """
        Check if a model has a known transformer layer structure.
        
        Args:
            model: Model to check
            
        Returns:
            bool: True if model has transformer layers
        """
        # BERT-style: .bert.encoder.layer or .encoder.layer
        if hasattr(model, 'bert') and hasattr(model.bert, 'encoder') and hasattr(model.bert.encoder, 'layer'):
            return True
        if hasattr(model, 'encoder') and hasattr(model.encoder, 'layer'):
            return True
        
        # GPT-2 style: .transformer.h
        if hasattr(model, 'transformer') and hasattr(model.transformer, 'h'):
            return True
        
        # LLaMA/Gemma style: .model.layers
        if hasattr(model, 'model') and hasattr(model.model, 'layers'):
            return True
        
        # Qwen style (alternative): .transformer.h
        # (already covered by GPT-2 check)
        
        return False
    
    def _register_layer_hooks(self, layer_modules):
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
            layer_modules: List to store (layer_name, module) tuples for later access
            
        Returns:
            List of hook handles
        """
        hooks = []
        
        # Hook ALL layers in the model (not just weight-bearing)
        # This provides complete relevance flow visualization
        # Users can filter for pruning-relevant layers later
        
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
            module.__dict__['_lrp_output'] = hidden_states
            
            # retain_grad() on non-leaf tensors so .grad is populated after backward().
            # Only call when requires_grad=True — matches LXT's official hook pattern:
            #   module.output.retain_grad() if module.output.requires_grad else None
            # Layer outputs are always non-leaf (computed from input_embeds), so
            # the is_leaf check is not needed.
            if hidden_states.requires_grad:
                hidden_states.retain_grad()
        
        # Hook ALL leaf modules in the model
        # This is UNIVERSAL - works with any PyTorch model structure
        for name, module in self.model.named_modules():
            # Only hook leaf modules (no children)
            # Leaf modules are the actual computation units (Linear, Conv, ReLU, etc.)
            # Container modules (Sequential, ModuleList, BertLayer, etc.) are skipped
            if len(list(module.children())) == 0:
                hooks.append(module.register_forward_hook(hook_hidden_activation))
                layer_modules.append((name, module))
        
        # Log summary with model-specific information
        if not layer_modules:
            logger.warning("LRP: no layers found for layer-wise relevance on %s; "
                           "per-layer scores will be empty.", type(self.model).__name__)
            logger.debug("LRP: model class %s.%s",
                         self.model.__class__.__module__, self.model.__class__.__name__)
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug("LRP: first 10 module types in model:")
                for i, (name, module) in enumerate(list(self.model.named_modules())[:10]):
                    logger.debug("LRP:   %d. %s: %s", i + 1, type(module).__name__, name)
        else:
            # Group by type for summary
            type_counts = {}
            for name, module in layer_modules:
                type_name = type(module).__name__
                type_counts[type_name] = type_counts.get(type_name, 0) + 1

            if not self._layer_hook_summary_printed:
                # Identify model architecture — unwrap _AutoWrapper if present
                display_model = self.model
                if (hasattr(display_model, 'model') and
                        hasattr(display_model.model, 'config') and
                        not hasattr(display_model, 'config')):
                    display_model = display_model.model
                model_name = type(display_model).__name__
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

                logger.info("LRP: registered hooks on %d layers for layer-wise relevance "
                            "(%s; types=%s). Tracking ALL layers — filter for pruning-relevant "
                            "ones with get_neuron_scores().",
                            len(layer_modules), arch, dict(sorted(type_counts.items())))

                # Show examples of each type (first occurrence)
                if logger.isEnabledFor(logging.DEBUG):
                    seen_types = set()
                    for name, module in layer_modules[:20]:  # Show first 20
                        type_name = type(module).__name__
                        if type_name not in seen_types:
                            logger.debug("LRP:   example %s: %s", type_name, name)
                            seen_types.add(type_name)
                    if len(layer_modules) > 20:
                        logger.debug("LRP:   ... and %d more layers", len(layer_modules) - 20)
                self._layer_hook_summary_printed = True

        return hooks


# Instance attributes that Zennit's canonizers set on modules (merge of batch norm, attribute canonizers).
_CANONIZED_ATTRS = ("forward", "eps", "weight", "bias", "running_mean", "running_var")


@contextlib.contextmanager
def _module_state_restored(model: Optional[nn.Module]):
    """Undo what a Zennit canonizer leaves on the modules, also when it fails half-way.

    Zennit's batch-norm canonizer (1.0.0) undoes its merge with ``object.__setattr__``. After its context
    exits the forward pass is the original one, but ``weight`` and ``bias`` stay behind as instance attributes
    and ``state_dict()`` returns the merged weights with an extra ``bias`` entry. Saving or pruning the model
    after an LRP run would then use the wrong tensors. A canonizer that raises half-way would also leave a
    ``forward`` override, a registered child or a changed ``eps`` behind.

    Restored: each module's parameter, buffer and child registries, and the instance attributes that Zennit's
    canonizers set (``_CANONIZED_ATTRS``). Other attributes are left alone, because a module may update its own
    state during the forward pass (a cached shape, a counter) and resetting that would break it. Tensors that a
    canonizer changes in place are not restored: the snapshot keeps references, not copies.
    Pass ``None`` to do nothing.
    """
    if model is None:
        yield
        return
    saved = [(m, {k: m.__dict__[k] for k in _CANONIZED_ATTRS if k in m.__dict__},
              dict(m._parameters), dict(m._buffers), dict(m._modules)) for m in model.modules()]
    try:
        yield
    finally:
        for m, attrs, params, buffers, children in saved:
            for key in _CANONIZED_ATTRS:
                if key in m.__dict__ and key not in attrs:
                    del m.__dict__[key]            # a shadow the canonizer left behind
            m.__dict__.update(attrs)               # the value that was there before
            for live, before in ((m._parameters, params), (m._buffers, buffers), (m._modules, children)):
                live.clear()
                live.update(before)


@contextlib.contextmanager
def _hooks_removed(hooks):
    """Remove the layer hooks when the block ends, also when the attribution raises."""
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()


class ZennitBackend:
    """
    Zennit backend for CNN models using traditional LRP rules.
    
    Supports: VGG, ResNet, EfficientNet, and other CNNs
    
    Uses composite rules:
    - EpsilonGammaBox: Combines ZBox (first layer), Gamma (conv), Epsilon (fc)
    - Proper LRP propagation through all layers
    """
    
    def __init__(self, model: nn.Module, config: Optional[Dict[str, Any]] = None):
        """
        Initialize Zennit backend.
        
        Args:
            model: CNN model to explain
            config: Optional configuration dict with:
                - epsilon: Stabilization for epsilon rule (default: 1e-6)
                - gamma: Gamma parameter for conv layers (default: 0.25)
                - low: Lower bound for input (for ZBox rule, default: 0)
                - high: Upper bound for input (for ZBox rule, default: 1).
                  The defaults fit unnormalised images only; a warning is raised
                  when the input lies outside [low, high].
                - canonizers: list of Zennit canonizers handed to the composite
                  (default: none), e.g. [zennit.torchvision.ResNetCanonizer()].
                  Zennit needs one to carry relevance through BatchNorm and
                  skip connections; a warning is raised when the model has
                  BatchNorm layers and none is given.
        """
        self.model = model
        self.config = config or {}
        # Avoid printing identical hook summaries on every sequential step.
        self._layer_hook_summary_printed = False
        
    def compute_lrp(
        self,
        inputs: Dict[str, torch.Tensor],
        target_spec,
        return_layer_wise: bool = False
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Compute LRP relevance using Zennit composites.
        
        Args:
            inputs: Model inputs dict (typically 'pixel_values' for vision)
            target_spec: Target specification (e.g., LogitTarget with class_idx)
            return_layer_wise: If True, return layer-wise contributions (default: False)
            
        Returns:
            Tuple of (relevance tensor, metadata dict)
            If return_layer_wise=True, metadata contains 'layer_wise_relevance' dict
            
        Note: Zennit layer-wise analysis is limited compared to LXT.
        Zennit composites modify backward rules but don't provide the same
        granular layer-wise relevance as LXT's gradient-based approach.
        """
        try:
            from zennit.composites import EpsilonGammaBox, EpsilonPlus, LayerMapComposite
            from zennit.rules import Epsilon, Pass, Norm
            from zennit.types import AvgPool, Activation, BatchNorm
            from zennit.layer import Sum
            from zennit.core import Composite
        except ImportError:
            raise ImportError(
                "Zennit library is required for CNN LRP. "
                "Install with: pip install zennit>=0.5.0"
            )
        
        # Get input tensor
        if 'pixel_values' in inputs:
            input_tensor = inputs['pixel_values']
        elif 'input' in inputs:
            input_tensor = inputs['input']
        else:
            # Try to get first tensor value
            input_tensor = next(iter(inputs.values()))
        
        # Ensure input tensor is on the same device as the model
        model_device = next(self.model.parameters()).device
        input_tensor = input_tensor.to(model_device).clone().detach()
        input_tensor.requires_grad = True
        
        # Get configuration
        epsilon = self.config.get('epsilon', 1e-6)
        gamma = self.config.get('gamma', 0.25)
        low = self.config.get('low', 0.0)
        high = self.config.get('high', 1.0)
        composite_type = self.config.get('composite', 'EpsilonGammaBox')
        canonizers = self.config.get('canonizers') or None

        # ZBox (first layer of EpsilonGammaBox) assumes low <= input <= high.
        zbox_covers_input = None
        if composite_type not in ('EpsilonAllLayers', 'EpsilonPlus'):
            with torch.no_grad():
                x = input_tensor.detach()
                try:                                  # expand the bounds the way Zennit's ZBox rule does
                    from zennit.core import expand as _expand
                    lo = _expand(low, x.shape, cut_batch_dim=True).to(dtype=x.dtype, device=x.device)
                    hi = _expand(high, x.shape, cut_batch_dim=True).to(dtype=x.dtype, device=x.device)
                    zbox_covers_input = bool(((x >= lo) & (x <= hi)).all())
                except Exception:                     # bounds Zennit itself will reject: let it say so
                    zbox_covers_input = None
            if zbox_covers_input is False:
                warnings.warn(
                    f"LRP (Zennit): the input (min {float(x.min()):.3g}, max {float(x.max()):.3g}) lies outside "
                    "the ZBox range [low, high] of the first layer, so the pixel map is not the one that rule "
                    "defines. For a normalised image pass config={'low': (0 - mean) / std, 'high': (1 - mean) / std} "
                    "as tensors shaped like the input.",
                    RuntimeWarning, stacklevel=2,
                )
        if canonizers is None and any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in self.model.modules()):
            warnings.warn(
                "LRP (Zennit): the model has BatchNorm layers and no canonizer was given, so relevance is not "
                "propagated by LRP rules through BatchNorm and skip connections. For a torchvision ResNet pass "
                "config={'canonizers': [zennit.torchvision.ResNetCanonizer()]}.",
                RuntimeWarning, stacklevel=2,
            )

        # Storage for layer modules (for layer-wise relevance)
        layer_modules = []
        hooks = []
        
        # Create composite
        if composite_type == 'EpsilonAllLayers':
            # Pure Epsilon for ALL layers (Conv2d, Linear) + Pass for activations/BN
            # Matches ia_sparsification's NameLayerMapComposite with all-Epsilon config
            import torch.nn as _nn
            composite = LayerMapComposite(layer_map=[
                (_nn.Conv2d, Epsilon(epsilon)),
                (_nn.Linear, Epsilon(epsilon)),
                (Activation, Pass()),
                (BatchNorm, Pass()),
                (AvgPool, Norm()),
                (Sum, Norm()),
            ], canonizers=canonizers)
        elif composite_type == 'EpsilonPlus':
            composite = EpsilonPlus(epsilon=epsilon, canonizers=canonizers)
        else:
            composite = EpsilonGammaBox(
                low=low,
                high=high,
                epsilon=epsilon,
                gamma=gamma,
                canonizers=canonizers,
            )

        # Storage for layer-wise data (must be collected INSIDE context)
        layer_wise_relevance = {}
        layer_wise_raw_relevance = {}
        layer_wise_activations = {}  # NEW: Raw activations for quantization
        layer_conservation_info = {}
        
        # Check if raw activations should be stored
        store_activations = self.config.get('store_activations', False)
        
        # Register composite with model
        # Hooks go on the original model, right before the block that removes them: nothing in between can raise.
        if return_layer_wise:
            hooks = self._register_layer_hooks(self.model, layer_modules)
        with _hooks_removed(hooks), _module_state_restored(self.model if canonizers else None), \
                composite.context(self.model) as modified_model:
            # Forward pass
            output = modified_model(input_tensor)
            
            # Get logits
            if hasattr(output, 'logits'):
                logits = output.logits
            else:
                logits = output
            
            # Compute target scalar
            target_scalar = target_spec.compute_scalar(logits, {"batch_idx": 0})
            
            # Backward pass - this uses LRP rules from the composite
            target_scalar.backward()
            
            # CRITICAL: Collect layer-wise relevance BEFORE exiting context
            # Must happen while gradients are still valid
            layer_wise_relevance = {}
            layer_wise_neuron_relevance = {}  # Full detail for pruning
            layer_wise_raw_relevance = {}  # Not meaningful for Zennit, but kept for API consistency
            layer_wise_activations = {}  # Raw activations for quantization
            layer_conservation_info = {}
            layer_type_map = {}  # Store module types for each layer
            
            if return_layer_wise and layer_modules:
                # Build layer type map
                for layer_name, layer_module in layer_modules:
                    layer_type_map[layer_name] = type(layer_module).__name__
                
                for layer_name, layer_module in layer_modules:
                    if '_lrp_output' in layer_module.__dict__:
                        layer_output = layer_module.__dict__['_lrp_output']
                        if isinstance(layer_output, torch.Tensor) and (layer_output.is_leaf or layer_output.retains_grad) and layer_output.grad is not None:
                            # Cast to float32 to prevent bfloat16 precision loss
                            activation = layer_output.float()
                            # output.grad after Zennit backward = pure LRP relevance
                            # (Zennit modifies backward pass to propagate LRP rules)
                            gradient = layer_output.grad.float().detach()
                            # activation * gradient = relevance contribution (consistent with LXT backend)
                            contribution = (activation.detach() * gradient).detach()
                            
                            # Format 1: Contribution summed over spatial dims (for analysis)
                            if contribution.dim() == 4:  # Conv2d: [batch, C, H, W]
                                layer_rel_summed = contribution.sum(dim=(2, 3))  # → [batch, C]
                            elif contribution.dim() == 3:
                                layer_rel_summed = contribution.sum(dim=-1)
                            elif contribution.dim() == 2:
                                layer_rel_summed = contribution
                            else:
                                layer_rel_summed = contribution
                            
                            layer_wise_relevance[layer_name] = layer_rel_summed
                            
                            # Format 2: activation*gradient (consistent with LXT backend)
                            layer_wise_neuron_relevance[layer_name] = contribution
                            
                            # Format 3: raw output.grad = pure LRP relevance signal
                            # This is what ia_sparsification uses for channel importance scoring
                            layer_wise_raw_relevance[layer_name] = gradient
                            
                            # Format 4: Raw activations (for quantization)
                            if store_activations:
                                layer_wise_activations[layer_name] = activation.detach()
                            
                            # Store info for this layer
                            layer_conservation_info[layer_name] = {
                                'shape': list(contribution.shape),
                                'total': layer_rel_summed.abs().sum().item(),
                                'mean': layer_rel_summed.mean().item(),
                                'std': layer_rel_summed.std(correction=0).item(),
                                'neuron_count': contribution.shape[1] if contribution.dim() >= 2 else 1,
                            }

            # Remove hooks before exiting context
            for hook in hooks:
                hook.remove()
            
            # Get relevance from input gradients
            # After LRP backward pass, input_tensor.grad contains relevances
            relevance = input_tensor.grad.detach()
        
        # Compute conservation error
        total_rel_in = relevance.sum().item()
        total_rel_out = target_scalar.item()
        conservation_error = abs(total_rel_in - total_rel_out)
        
        metadata = {
            'backend': 'zennit',
            'architecture': 'cnn',
            'conservation_error': conservation_error,
            'total_relevance_in': total_rel_in,
            'total_relevance_out': total_rel_out,
            'target_scalar_value': total_rel_out,  # CRITICAL: Return backend's target scalar
            'composite': composite_type,
            'epsilon': epsilon,
            'gamma': gamma,
            'canonizers': [type(c).__name__ for c in canonizers] if canonizers else [],
            'zbox_range_covers_input': zbox_covers_input,
        }
        
        # Add layer-wise relevance to metadata if computed (optionally filtered by config)
        if return_layer_wise and layer_wise_relevance:
            layers_list = self.config.get('layer_wise_layers')
            pattern = self.config.get('layer_wise_pattern')
            if layers_list is not None or pattern is not None:
                layer_wise_relevance = filter_layer_wise(layer_wise_relevance, layers_list, pattern)
                layer_wise_neuron_relevance = filter_layer_wise(layer_wise_neuron_relevance, layers_list, pattern)
                layer_wise_raw_relevance = filter_layer_wise(layer_wise_raw_relevance, layers_list, pattern)
                layer_conservation_info = filter_layer_wise(layer_conservation_info, layers_list, pattern)
                if store_activations:
                    layer_wise_activations = filter_layer_wise(layer_wise_activations, layers_list, pattern)
            
            metadata['layer_wise_relevance'] = layer_wise_relevance
            metadata['layer_wise_neuron_relevance'] = layer_wise_neuron_relevance
            metadata['layer_wise_raw_relevance'] = layer_wise_raw_relevance
            metadata['num_layers'] = len(layer_wise_relevance)
            metadata['layer_conservation_info'] = layer_conservation_info
            metadata['layer_type_map'] = layer_type_map  # Store module types for each layer
            
            # Add raw activations if requested
            if store_activations and layer_wise_activations:
                metadata['layer_wise_activations'] = layer_wise_activations
            
            sum_layer_relevances = sum(info['total'] for info in layer_conservation_info.values())
            metadata['sum_layer_relevances'] = sum_layer_relevances
            
            # Count layer types from canonical hook registry
            linear_count = sum(
                1 for type_name in layer_type_map.values()
                if type_name in ['Linear', 'Conv1d', 'Conv1D', 'Conv2d', 'Conv3d', 'Embedding']
            )
            all_layers_count = len(layer_type_map)
            
            metadata['linear_layers'] = linear_count
            metadata['all_layers'] = all_layers_count
            
            activation_note = "\n4. 'layer_wise_activations': Raw activation values (for quantization)" if store_activations else ""
            metadata['interpretation_note'] = (
                "Layer-wise data provides THREE formats:\n"
                "1. 'layer_wise_relevance': Contribution summed over spatial/neurons (for analysis)\n"
                "2. 'layer_wise_neuron_relevance': Full filter/neuron-level contribution (for detailed analysis)\n"
                "3. 'layer_wise_raw_relevance': Raw gradient (NOT meaningful for Zennit, kept for API consistency)"
                f"{activation_note}\n\n"
                f"Conv/Linear layers: {linear_count}\n"
                f"All tracked layers: {all_layers_count}\n\n"
                "Access methods:\n"
                "- raw.get_neuron_scores() for per-filter/neuron importance\n"
                "- raw.get_layer_scores() for per-layer importance\n"
                "- raw.metadata['layer_wise_neuron_relevance'] for full filter/neuron-level data\n\n"
                "NOTE: Zennit raw gradients are cumulative and not meaningful for per-layer analysis."
            )
        
        return relevance, metadata
    
    def _register_layer_hooks(self, model, layer_modules):
        """
        Register forward hooks on ALL leaf modules for CNNs.
        
        UNIVERSAL COMPATIBILITY: Works with ANY CNN by hooking all leaf modules.
        Tested with: VGG, ResNet, EfficientNet, MobileNet, DenseNet.
        
        This provides comprehensive coverage for:
        - Analysis: Full relevance flow through the network (all layer types)
        - Pruning: Filter for weight-bearing layers (Conv, Linear)
        - Quantization: All layers including activations (ReLU, etc.)
        
        Captures ALL layer types:
        - Weight-bearing: Conv*, Linear
        - Activations: ReLU, ReLU6, LeakyReLU, etc.
        - Pooling: MaxPool, AvgPool, AdaptiveAvgPool
        - Normalization: BatchNorm, GroupNorm, LayerNorm
        - Dropout: Dropout, Dropout2d
        - Other: Flatten, etc.
        
        Args:
            model: CNN model
            layer_modules: List to store (layer_name, module) tuples
            
        Returns:
            List of hook handles
        """
        hooks = []
        
        def hook_activation(module, input, output):
            """Hook to save activation and enable gradient retention."""
            if isinstance(output, tuple):
                output = output[0]
            # Skip if output is not a tensor
            if not isinstance(output, torch.Tensor):
                return
            module.__dict__['_lrp_output'] = output
            if output.requires_grad:
                output.retain_grad()
        
        # Hook ALL leaf modules in the model
        for name, module in model.named_modules():
            # Only hook leaf modules (no children)
            if len(list(module.children())) == 0:
                hooks.append(module.register_forward_hook(hook_activation))
                layer_modules.append((name, module))
        
        if not layer_modules:
            logger.warning("LRP: no layers found for layer-wise relevance; "
                           "per-layer scores will be empty.")
        else:
            # Group by type for summary
            type_counts = {}
            for name, module in layer_modules:
                type_name = type(module).__name__
                type_counts[type_name] = type_counts.get(type_name, 0) + 1
            if not self._layer_hook_summary_printed:
                logger.info("LRP: registered hooks on %d layers for layer-wise relevance "
                            "(types=%s). Tracking ALL layers — filter for pruning-relevant "
                            "ones with get_neuron_scores().",
                            len(layer_modules), dict(sorted(type_counts.items())))
                self._layer_hook_summary_printed = True
        
        return hooks


class BackendSelector:
    """
    Selects appropriate LRP backend based on model architecture.
    """
    
    @staticmethod
    def select_backend(
        model: nn.Module,
        config: Optional[Dict[str, Any]] = None
    ) -> Tuple[Any, ArchitectureType]:
        """
        Select and initialize appropriate LRP backend.
        
        Args:
            model: Model to explain
            config: Optional configuration dict
            
        Returns:
            Tuple of (backend instance, architecture type)
            
        Raises:
            ValueError: If architecture is unknown or unsupported
        """
        # Detect architecture
        arch_type = ArchitectureDetector.detect(model)
        
        if arch_type == ArchitectureType.UNKNOWN:
            raise ValueError(
                "Could not detect model architecture. "
                "Model must be either a transformer (with attention layers) "
                "or a CNN (with Conv2d layers)."
            )
        
        # Create appropriate backend
        if arch_type == ArchitectureType.TRANSFORMER:
            backend = LXTBackend(model, config)
            backend.patch_model()
        elif arch_type == ArchitectureType.CNN:
            backend = ZennitBackend(model, config)
        else:
            raise ValueError(f"Unsupported architecture type: {arch_type}")
        
        return backend, arch_type
