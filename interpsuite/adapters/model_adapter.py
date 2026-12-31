"""
Model adapter for unified model loading and preparation.

Provides a consistent interface for loading models from HuggingFace
or custom PyTorch modules, with utilities for hashing and preparation.
"""

import hashlib
from typing import Optional, Union, Tuple, Any

import torch
import torch.nn as nn


class ModelAdapter:
    """
    Unified interface for loading and preparing models for explanation.
    
    This class provides static methods for:
    - Loading models from HuggingFace or local paths
    - Computing deterministic hashes of model parameters
    - Extracting embedding layers for gradient-based methods
    - Preparing models for explanation (eval mode, etc.)
    
    Example:
        >>> model = ModelAdapter.load_model("textattack/bert-base-uncased-SST-2")
        >>> model_hash = ModelAdapter.get_model_hash(model)
        >>> model = ModelAdapter.prepare_for_explanation(model)
    """
    
    @staticmethod
    def load_model(
        model_name_or_path: str,
        precision: torch.dtype = torch.float32,
        device: str = "cuda",
        task: str = "text-classification",
        token: Optional[str] = None
    ) -> nn.Module:
        """
        Load model from HuggingFace or local path.
        
        Args:
            model_name_or_path: HuggingFace model name or local path
            precision: Torch dtype for model weights
            device: Device to load model on ("cuda", "cpu", "auto")
            task: Task type for selecting appropriate model class
            token: Optional HuggingFace token for private models
            
        Returns:
            Loaded PyTorch model
            
        Raises:
            ValueError: If task type is not supported
        """
        try:
            from transformers import (
                AutoModelForSequenceClassification,
                AutoModelForCausalLM,
                AutoModelForImageClassification,
                AutoModel
            )
        except ImportError:
            raise ImportError("transformers is required. Install with: pip install transformers")
        
        # Handle device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Select model class based on task
        model_classes = {
            "text-classification": AutoModelForSequenceClassification,
            "sequence-classification": AutoModelForSequenceClassification,
            "causal-lm": AutoModelForCausalLM,
            "text-generation": AutoModelForCausalLM,
            "generation": AutoModelForCausalLM,  # canonical task name
            "image-classification": AutoModelForImageClassification,
            "feature-extraction": AutoModel,
        }
        
        if task not in model_classes:
            raise ValueError(
                f"Unsupported task: {task}. "
                f"Supported tasks: {list(model_classes.keys())}"
            )
        
        model_class = model_classes[task]
        
        # Load model
        model = model_class.from_pretrained(
            model_name_or_path,
            torch_dtype=precision,
            token=token
        )
        
        model = model.to(device)
        model.eval()
        
        return model
    
    @staticmethod
    def get_model_hash(model: nn.Module, length: int = 16) -> str:
        """
        Compute deterministic hash of model parameters.
        
        Uses SHA256 on concatenated parameter tensors to create
        a unique fingerprint of the model weights.
        
        Args:
            model: PyTorch model to hash
            length: Number of hex characters to return (max 64)
            
        Returns:
            Hexadecimal hash string of specified length
            
        Example:
            >>> hash_str = ModelAdapter.get_model_hash(model)
            >>> print(hash_str)  # 'a3f8b2c9d1e4f567'
        """
        hasher = hashlib.sha256()
        
        for name, param in sorted(model.named_parameters()):
            # Include parameter name for ordering consistency
            hasher.update(name.encode())
            # Include parameter data
            hasher.update(param.data.cpu().numpy().tobytes())
        
        return hasher.hexdigest()[:length]
    
    @staticmethod
    def get_model_arch_hash(model: nn.Module, length: int = 16) -> str:
        """
        Compute hash of model architecture (graph structure).
        
        DLBacktrace depends on graph structure, not just weights.
        This hash captures the model's architecture independently of parameter values.
        
        Uses SHA256 on the string representation of the model to create
        a unique fingerprint of the model's computational graph.
        
        Args:
            model: PyTorch model to hash
            length: Number of hex characters to return (max 64)
            
        Returns:
            Hexadecimal hash string of specified length
            
        Example:
            >>> arch_hash = ModelAdapter.get_model_arch_hash(model)
            >>> print(arch_hash)  # 'b4g9c3d8e2f5a671'
        """
        hasher = hashlib.sha256()
        hasher.update(str(model).encode())
        return hasher.hexdigest()[:length]
    
    @staticmethod
    def get_embedding_layer(model: nn.Module) -> Optional[nn.Module]:
        """
        Extract the input embedding layer from a model.

        Needed for gradient-based methods that operate on embeddings.
        Handles different transformer architectures (BERT, GPT-2, etc.)
        and multimodal models (Gemma3ForConditionalGeneration, LLaVA, ...).

        Resolution order:
          1. ``model.get_input_embeddings()`` — HuggingFace's standard API.
             This is critical for multimodal models like Gemma3 where the
             first ``nn.Embedding`` reached by ``named_modules()`` traversal
             is the vision tower's position_embedding (4096 entries) — using
             it for text token IDs causes a CUDA index-out-of-bounds assert.
             ``get_input_embeddings()`` correctly returns the text token
             embedding (e.g. ``language_model.embed_tokens``).
          2. Common attribute paths (BERT-style, GPT-style, LLaMA-style).
          3. First ``nn.Embedding`` found via ``named_modules()`` (last resort).

        Args:
            model: PyTorch model (typically a transformer)

        Returns:
            The embedding layer, or None if not found
        """
        # 1. HuggingFace standard API (preferred — handles multimodal correctly)
        if hasattr(model, "get_input_embeddings") and callable(
            getattr(model, "get_input_embeddings", None)
        ):
            try:
                embed = model.get_input_embeddings()
                if isinstance(embed, nn.Embedding):
                    return embed
            except Exception:
                pass

        # 2. Try common embedding layer attribute paths
        embedding_attrs = [
            # BERT-style
            ("bert", "embeddings", "word_embeddings"),
            ("roberta", "embeddings", "word_embeddings"),
            ("distilbert", "embeddings", "word_embeddings"),
            # GPT-style
            ("transformer", "wte"),
            ("gpt2", "wte"),
            # Generic
            ("embeddings", "word_embeddings"),
            ("embed_tokens",),
            ("wte",),
            # LLaMA / Qwen / Gemma text-only models (model.embed_tokens)
            ("model", "embed_tokens"),
            # Multimodal text backbone (e.g. Gemma3ForConditionalGeneration)
            ("language_model", "embed_tokens"),
            ("model", "language_model", "embed_tokens"),
        ]

        for attr_path in embedding_attrs:
            try:
                layer = model
                for attr in attr_path:
                    layer = getattr(layer, attr)
                if isinstance(layer, nn.Embedding):
                    return layer
            except AttributeError:
                continue

        # 3. Last resort: first nn.Embedding via named_modules().
        # WARNING: in multimodal models this can return the vision position
        # embedding (small vocab) before the text token embedding. The earlier
        # branches should catch all real cases — this is only a safety net.
        for name, module in model.named_modules():
            if isinstance(module, nn.Embedding):
                return module

        return None
    
    @staticmethod
    def prepare_for_explanation(model: nn.Module, method: Any = None) -> nn.Module:
        """
        Prepare model for explanation by enabling eval mode and gradients (if needed).

        Method-aware gradient enabling.
        DLBacktrace does not use gradients, so we don't enable them unnecessarily.

        This sets the model to evaluation mode (disabling dropout, etc.)
        and conditionally enables gradients based on method requirements.

        .. warning::
            **Side effect:** When ``requires_gradients=True`` (the default), this method
            sets ``padding_idx = None`` on any ``nn.Embedding`` layer that has one.
            This is a **permanent in-place mutation** of the model — the original
            ``padding_idx`` is not restored after the explanation run.
            If you need to preserve the original ``padding_idx`` (e.g. for training
            after explanation), save and restore it manually.

        Args:
            model: PyTorch model to prepare
            method: Attribution method (optional). If provided, checks requires_gradients flag.

        Returns:
            The prepared model (same object, modified in place)
        """
        model.eval()
        
        # Check if method requires gradients (default: True for backward compatibility)
        requires_gradients = getattr(method, "requires_gradients", True)
        
        if requires_gradients:
            # Ensure all parameters can compute gradients EXCEPT embedding weights
            # with padding_idx. Enabling requires_grad on such embeddings triggers
            # _no_grad_embedding_renorm_ during forward, which causes CUDA asserts
            # on models with custom embedding classes (e.g. Gemma3TextScaledWordEmbedding).
            # IG/LRP don't need gradients on embedding weights — they compute
            # gradients w.r.t. the embedding OUTPUT (inputs_embeds), not the weight.
            for name, param in model.named_parameters():
                param.requires_grad_(True)
            
            # Disable requires_grad on embedding weights with padding_idx
            for module in model.modules():
                if isinstance(module, torch.nn.Embedding) and module.padding_idx is not None:
                    module.padding_idx = None
        
        return model
    
    @staticmethod
    def get_model_info(model: nn.Module) -> dict:
        """
        Get summary information about a model.
        
        Args:
            model: PyTorch model
            
        Returns:
            Dictionary with model information
        """
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        # Get device
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = "unknown"
        
        # Get dtype
        try:
            dtype = next(model.parameters()).dtype
        except StopIteration:
            dtype = "unknown"
        
        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "device": str(device),
            "dtype": str(dtype),
            "class_name": model.__class__.__name__,
        }
