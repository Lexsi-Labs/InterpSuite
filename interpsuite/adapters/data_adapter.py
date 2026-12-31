"""
Data adapter for standardized input preprocessing.

Provides utilities for tokenizing text inputs and preparing them
for model consumption with consistent interfaces.
"""

import hashlib
from typing import Dict, List, Optional, Union, Tuple, Any

import torch
import numpy as np


class DataAdapter:
    """
    Standardized data loading and preprocessing.
    
    Provides methods for:
    - Tokenizing text inputs
    - Batch preparation with padding
    - Computing input hashes for tracking
    
    Example:
        >>> from transformers import AutoTokenizer
        >>> tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        >>> input_data = DataAdapter.prepare_input(
        ...     "This movie is great!",
        ...     tokenizer
        ... )
    """
    
    @staticmethod
    def prepare_input(
        text: Union[str, List[str]],
        tokenizer: Any,
        max_length: int = 512,
        padding: str = "max_length",
        truncation: bool = True,
        return_tensors: str = "pt",
        device: Optional[str] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Tokenize and prepare input for model.
        
        Args:
            text: Input text string or list of strings
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length
            padding: Padding strategy ("max_length", "longest", False)
            truncation: Whether to truncate long sequences
            return_tensors: Return type ("pt" for PyTorch)
            device: Device to move tensors to (optional)
            
        Returns:
            Dictionary with 'input_ids' and 'attention_mask' tensors
        """
        # Handle single string vs list
        if isinstance(text, str):
            text = [text]
        
        # Tokenize
        encoded = tokenizer(
            text,
            max_length=max_length,
            padding=padding,
            truncation=truncation,
            return_tensors=return_tensors
        )
        
        # Move to device if specified
        if device is not None:
            encoded = {k: v.to(device) for k, v in encoded.items()}
        
        return dict(encoded)

    @staticmethod
    def prepare_image_input(
        images: Union[str, List[str], Any], # str path or PIL Image
        processor: Any,
        return_tensors: str = "pt",
        device: Optional[str] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Prepare image input for model.
        
        Args:
            images: Image path(s), URL(s), or PIL Image object(s)
            processor: HuggingFace ImageProcessor
            return_tensors: Return type ("pt")
            device: Device to move tensors to
            
        Returns:
            Dictionary with 'pixel_values'
        """
        # Processor handles list vs single, paths vs PIL automatically usually
        # But we ensure it's a list if it's a list of paths
        
        encoded = processor(images, return_tensors=return_tensors)
        
        if device is not None:
            encoded = {k: v.to(device) for k, v in encoded.items()}
            
        return dict(encoded)
    
    @staticmethod
    def get_tokens(
        input_ids: torch.Tensor,
        tokenizer: Any,
        prompt_length: Optional[int] = None,
        skip_special_tokens: bool = False
    ) -> List[str]:
        """
        Convert input IDs back to token strings.
        
        Args:
            input_ids: Token ID tensor (batch_size, seq_len) or (seq_len,)
            tokenizer: HuggingFace tokenizer
            prompt_length: Optional length to limit tokens (for generation, prompt-only)
            skip_special_tokens: Whether to skip [CLS], [SEP], etc.
            
        Returns:
            List of token strings
        """
        if input_ids.dim() == 2:
            input_ids = input_ids[0]  # Take first example
        
        # Enforce generation token boundaries (prompt-only)
        if prompt_length is not None:
            input_ids = input_ids[:prompt_length]
        
        tokens = tokenizer.convert_ids_to_tokens(
            input_ids.tolist(),
            skip_special_tokens=skip_special_tokens
        )
        
        return tokens
    
    @staticmethod
    def get_input_hash(
        inputs: Dict[str, torch.Tensor],
        task_type: str,
        length: int = 16,
        generation_config: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Compute task-aware hash of input for tracking and deduplication.
        
        Task-aware version that handles all DLBacktrace tasks.
        For generation, includes generation config in hash.
        
        Args:
            inputs: Input dict with task-specific keys (input_ids, pixel_values)
            task_type: Task type (text-classification, image-classification, generation)
            length: Number of hex characters to return
            generation_config: Optional generation config dict (for generation tasks)
            
        Returns:
            Hexadecimal hash string
            
        Raises:
            ValueError: If task_type is not supported
        """
        from interpsuite.core.modality import get_input_tensor_for_task, normalize_task_name
        hasher = hashlib.sha256()
        tensor = get_input_tensor_for_task(inputs, task_type)
        hasher.update(tensor.detach().cpu().numpy().tobytes())
        canonical_task = normalize_task_name(task_type)
        if canonical_task == "generation" and generation_config is not None:
            hasher.update(repr(generation_config).encode())
        
        return hasher.hexdigest()[:length]
    
    @staticmethod
    def batch_prepare(
        texts: List[str],
        tokenizer: Any,
        batch_size: int = 8,
        max_length: int = 512,
        device: Optional[str] = None
    ):
        """
        Batch processing with padding.
        
        Generator that yields batches of tokenized inputs.
        
        Args:
            texts: List of input texts
            tokenizer: HuggingFace tokenizer
            batch_size: Number of examples per batch
            max_length: Maximum sequence length
            device: Device to move tensors to
            
        Yields:
            Dictionary with 'input_ids' and 'attention_mask' for each batch
        """
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            encoded = tokenizer(
                batch_texts,
                max_length=max_length,
                padding="longest",
                truncation=True,
                return_tensors="pt"
            )
            
            if device is not None:
                encoded = {k: v.to(device) for k, v in encoded.items()}
            
            yield dict(encoded)
            
    @staticmethod
    def batch_prepare_images(
        images: List[Any], # Paths or PIL images
        processor: Any,
        batch_size: int = 8,
        device: Optional[str] = None
    ):
        """
        Batch processing for images.
        
        Args:
            images: List of image paths or PIL objects
            processor: HuggingFace ImageProcessor
            batch_size: Size of batches
            device: Device to move tensors to
            
        Yields:
            Dictionary with 'pixel_values'
        """
        for i in range(0, len(images), batch_size):
            batch_imgs = images[i:i + batch_size]
            encoded = processor(batch_imgs, return_tensors="pt")
            
            if device is not None:
                encoded = {k: v.to(device) for k, v in encoded.items()}
            
            yield dict(encoded)
    
    @staticmethod
    def get_input_info(
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, Any]:
        """
        Get summary information about input data.
        
        Args:
            input_ids: Input token IDs tensor
            attention_mask: Optional attention mask tensor
            
        Returns:
            Dictionary with input information
        """
        batch_size = input_ids.shape[0]
        seq_length = input_ids.shape[1]
        
        info = {
            "batch_size": batch_size,
            "sequence_length": seq_length,
            "device": str(input_ids.device),
            "dtype": str(input_ids.dtype),
        }
        
        if attention_mask is not None:
            # Count actual tokens (not padding)
            actual_lengths = attention_mask.sum(dim=1).tolist()
            info["actual_lengths"] = actual_lengths
            info["avg_length"] = sum(actual_lengths) / len(actual_lengths)
        
        return info
