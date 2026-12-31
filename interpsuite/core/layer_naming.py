"""
Layer naming utilities for clear, consistent layer identification across architectures.

Provides human-readable layer names that distinguish between different layer types
(e.g., attention projections vs MLP layers) and work across all major model families.
"""

from typing import Dict, Optional, Tuple
import re


class LayerNameFormatter:
    """
    Formats layer names for clear display and identification.
    
    Handles:
    - Distinguishing attention projections (Q/K/V/O) from other linear layers
    - Identifying MLP/FFN layers
    - Recognizing layer types (conv, norm, activation, etc.)
    - Supporting all major architectures
    """
    
    # Architecture-specific patterns — removed (was defined but never used).
    # detect_architecture() uses direct string matching on layer names.
    ARCHITECTURE_PATTERNS: dict = {}

    # Layer type identification patterns (architecture-agnostic)
    LAYER_TYPE_PATTERNS = {
        # Attention projections
        'Attn-Q': [r'\.q_proj$', r'\.query$', r'\.self\.q$', r'\.q_lin$', r'\.query_proj$'],
        'Attn-K': [r'\.k_proj$', r'\.key$', r'\.self\.k$', r'\.k_lin$', r'\.key_proj$'],
        'Attn-V': [r'\.v_proj$', r'\.value$', r'\.self\.v$', r'\.v_lin$', r'\.value_proj$'],
        'Attn-O': [r'\.o_proj$', r'\.out_proj$', r'\.attention\.output\.dense$', r'\.attn\.o$', r'\.attn\.proj$', r'\.out_lin$'],
        'Attn-QKV': [r'\.c_attn$', r'\.qkv$'],  # Combined projections
        
        # Cross-attention (encoder-decoder models)
        'CrossAttn-Q': [r'\.EncDecAttention\.q$', r'\.encoder_attn\.q_proj$'],
        'CrossAttn-K': [r'\.EncDecAttention\.k$', r'\.encoder_attn\.k_proj$'],
        'CrossAttn-V': [r'\.EncDecAttention\.v$', r'\.encoder_attn\.v_proj$'],
        'CrossAttn-O': [r'\.EncDecAttention\.o$', r'\.encoder_attn\.out_proj$'],
        
        # MLP/FFN projections
        'MLP-Gate': [r'\.gate_proj$', r'\.wi_1$', r'\.mlp\.w1$'],
        'MLP-Up': [r'\.up_proj$', r'\.wi$', r'\.wi_0$', r'\.mlp\.w2$'],
        'MLP-Down': [r'\.down_proj$', r'\.wo$'],
        'MLP-Int': [r'\.intermediate\.dense$', r'\.mlp\.c_fc$', r'\.mlp\.fc1$', r'\.ffn\.lin1$'],
        'MLP-Out': [r'\.output\.dense$', r'\.mlp\.c_proj$', r'\.mlp\.fc2$', r'\.ffn\.lin2$'],
        
        # Normalization
        'LayerNorm': [r'^LayerNorm$', r'\.ln_\d+$', r'_layernorm$', r'\.norm\d*$', r'\.layer_norm$'],
        'BatchNorm': [r'^BatchNorm\d*d$', r'\.bn\d*$'],
        'RMSNorm': [r'^RMSNorm$', r'\.rmsnorm$'],
        
        # Convolution
        'Conv1d': [r'^Conv1d$', r'\.conv1d$'],
        'Conv2d': [r'^Conv2d$', r'\.conv\d*$', r'^conv\d+$'],
        'Conv3d': [r'^Conv3d$', r'\.conv3d$'],
        'DepthwiseConv': [r'depthwise_conv$', r'\.dw_conv$'],
        
        # Linear/Dense
        # NOTE: Removed broad patterns that caused VGG19 bug (r'\.fc', r'\.dense', r'^fc', r'^classifier\.\d+')
        # Module type will handle most Linear layers correctly
        # Only keep very specific patterns that won't over-match
        'Linear': [r'^Linear$', r'\.pooler\.dense$'],
        
        # Embeddings
        'Embedding': [r'^Embedding$', r'\.embed_tokens$', r'\.word_embeddings$', r'\.position_embeddings$', r'\.token_type_embeddings$', r'\.wte$', r'\.wpe$'],
        'PatchEmbed': [r'patch_embed\.proj$'],
        
        # Pooling
        'MaxPool': [r'^MaxPool\d*d$', r'\.maxpool$'],
        'AvgPool': [r'^AvgPool\d*d$', r'\.avgpool$'],
        'AdaptiveAvgPool': [r'^AdaptiveAvgPool\d*d$'],
        
        # Activation functions
        'GELU': [r'^GELU$', r'^NewGELUActivation$', r'\.gelu$'],
        'ReLU': [r'^ReLU\d*$', r'\.relu$'],
        'SiLU': [r'^SiLU$', r'\.silu$', r'^Swish$'],
        'Tanh': [r'^Tanh$', r'\.tanh$'],
        'Sigmoid': [r'^Sigmoid$', r'\.sigmoid$'],
        'Softmax': [r'^Softmax$', r'\.softmax$'],
        
        # Regularization
        'Dropout': [r'^Dropout\d*$', r'\.dropout$', r'\.resid_dropout$', r'\.attn_dropout$'],
        
        # Squeeze-and-Excitation
        'SE-Reduce': [r'\.se_reduce$', r'\._se_reduce$'],
        'SE-Expand': [r'\.se_expand$', r'\._se_expand$'],
        
        # Recurrent
        'LSTM': [r'^lstm$', r'\.lstm$', r'^LSTM$'],
        'GRU': [r'^gru$', r'\.gru$', r'^GRU$'],
        
        # Special layers
        'Pooler': [r'\.pooler\.dense$'],
        'LM-Head': [r'^lm_head$'],
        'Classifier': [r'^classifier$', r'\.classifier$'],
        'QA-Outputs': [r'\.qa_outputs$'],
    }
    
    @classmethod
    def detect_architecture(cls, layer_names: list) -> str:
        """
        Detect model architecture from layer names.
        
        Args:
            layer_names: List of layer names from the model
            
        Returns:
            Architecture identifier: 'bert', 'roberta', 'distilbert', 'deberta', 
            'gpt2', 'gpt_neo', 'llama', 'mistral', 'qwen', 't5', 'bart',
            'vgg', 'resnet', 'efficientnet', 'vit', 'swin', 'lstm', 'gru', or 'unknown'
        """
        layer_str = ' '.join(layer_names).lower()
        
        # Check for specific architecture patterns (most specific first)
        
        # Text models - Encoder-only
        if 'distilbert' in layer_str or '.q_lin' in layer_str:
            return 'distilbert'
        elif 'deberta' in layer_str or 'query_proj' in layer_str:
            return 'deberta'
        elif 'roberta' in layer_str:
            return 'roberta'
        elif 'bert' in layer_str or '.attention.self.query' in layer_str:
            return 'bert'
        
        # Text models - Decoder-only
        elif 'qwen' in layer_str or ('.w1' in layer_str and '.w2' in layer_str):
            return 'qwen'
        elif 'mistral' in layer_str:
            return 'mistral'
        elif 'llama' in layer_str or 'vicuna' in layer_str or 'alpaca' in layer_str:
            return 'llama'
        elif 'gpt-neo' in layer_str or 'gpt_neo' in layer_str or 'gptneo' in layer_str:
            return 'gpt_neo'
        elif 'gpt' in layer_str or '.c_attn' in layer_str:
            return 'gpt2'
        
        # Text models - Encoder-Decoder
        elif 't5' in layer_str or 'SelfAttention' in ' '.join(layer_names):
            return 't5'
        elif 'bart' in layer_str or 'encoder_attn' in layer_str:
            return 'bart'
        
        # Vision models - Transformers
        elif 'swin' in layer_str or 'patch_merging' in layer_str:
            return 'swin'
        elif 'vit' in layer_str or 'patch_embed' in layer_str:
            return 'vit'
        
        # Vision models - CNNs
        elif 'efficientnet' in layer_str or '_expand_conv' in layer_str or '_depthwise_conv' in layer_str:
            return 'efficientnet'
        elif 'resnet' in layer_str or any('.layer1.' in name or '.layer2.' in name for name in layer_names):
            return 'resnet'
        elif 'vgg' in layer_str or (any('features.' in name for name in layer_names[:10]) and 
                                     any('classifier.' in name for name in layer_names[-5:])):
            return 'vgg'
        
        # RNN models
        elif any('lstm' in name.lower() for name in layer_names):
            return 'lstm'
        elif any('gru' in name.lower() for name in layer_names):
            return 'gru'
        
        # Generic CNN detection (fallback)
        elif any('conv' in name.lower() for name in layer_names[:10]):
            return 'cnn'
        
        else:
            return 'unknown'
    
    @classmethod
    def format_layer_name(cls, layer_name: str, layer_type: Optional[str] = None, 
                         architecture: Optional[str] = None) -> str:
        """
        Format a layer name for clear display.
        
        Args:
            layer_name: Original layer name (e.g., 'bert.encoder.layer.8.attention.self.query')
            layer_type: Optional layer type from module inspection
            architecture: Optional architecture hint
            
        Returns:
            Formatted name with clear role identification
            
        Examples:
            'bert.encoder.layer.8.attention.self.query' -> 'L8.Attention-Q'
            'model.layers.10.mlp.gate_proj' -> 'L10.MLP-Gate'
            'features.0' -> 'Conv-0'
        """
        # Extract layer number if present
        layer_num = cls._extract_layer_number(layer_name)
        
        # Identify layer role
        role = cls._identify_layer_role(layer_name, layer_type)
        
        # Format based on architecture
        if layer_num is not None:
            return f"L{layer_num}.{role}"
        else:
            return role
    
    @classmethod
    def _extract_layer_number(cls, layer_name: str) -> Optional[int]:
        """Extract layer/block number from layer name."""
        # Common patterns for layer numbers (ordered by specificity)
        patterns = [
            r'\.encoder\.layer\.(\d+)\.',  # BERT: encoder.layer.8.
            r'\.decoder\.layer\.(\d+)\.',  # BERT decoder
            r'\.layers\.(\d+)\.',  # LLaMA: model.layers.10.
            r'\.h\.(\d+)\.',  # GPT-2: transformer.h.11.
            r'\.block\.(\d+)\.',  # T5: block.5.
            r'\.blocks\.(\d+)\.',  # ViT: blocks.7.
            r'\.layer(\d+)\.',  # ResNet: layer1., layer2.
            r'\.transformer\.layer\.(\d+)\.',  # Generic transformer
            r'\.encoder\.layers\.(\d+)\.',  # Some encoder architectures
            r'\.decoder\.layers\.(\d+)\.',  # Some decoder architectures
        ]
        
        for pattern in patterns:
            match = re.search(pattern, layer_name)
            if match:
                return int(match.group(1))
        
        return None
    
    @classmethod
    def _identify_layer_role(cls, layer_name: str, layer_type: Optional[str] = None) -> str:
        """
        Identify the role/function of a layer.
        
        Returns a clear, concise role identifier like:
        - 'Attention-Q', 'Attention-K', 'Attention-V', 'Attention-O'
        - 'MLP-Gate', 'MLP-Up', 'MLP-Down'
        - 'LayerNorm-Pre', 'LayerNorm-Post'
        - 'Conv-0', 'Linear-Classifier'
        """
        # PRIORITY 1: Use actual module type if provided (most reliable)
        if layer_type:
            # For specific layer types, try to find more descriptive role from name patterns
            # But only for attention/MLP layers where the pattern adds semantic meaning
            if layer_type in ['Linear', 'Conv1D', 'Conv1d']:
                # Check if this is an attention or MLP layer with semantic meaning
                for role, patterns in cls.LAYER_TYPE_PATTERNS.items():
                    # Only check attention and MLP patterns (they add semantic value)
                    if any(x in role for x in ['Attn', 'MLP', 'CrossAttn']):
                        for pattern in patterns:
                            if re.search(pattern, layer_name):
                                return role
                # If no semantic pattern found, return the module type
                return layer_type
            else:
                # For other types (ReLU, Dropout, etc.), just return the type
                return layer_type
        
        # PRIORITY 2: Try layer type patterns (for when module type not available)
        for role, patterns in cls.LAYER_TYPE_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, layer_name):
                    return role
        
        # PRIORITY 3: Last resort - use end of layer name
        parts = layer_name.split('.')
        if len(parts) > 0:
            return parts[-1].replace('_', '-').title()
        
        return 'Unknown'
    
    @classmethod
    def create_display_mapping(cls, layer_names: list, layer_type_map: Optional[Dict[str, str]] = None,
                              architecture: Optional[str] = None) -> Dict[str, str]:
        """
        Create a mapping from original layer names to display names.
        
        Args:
            layer_names: List of original layer names
            layer_type_map: Optional mapping of layer names to module types
            architecture: Optional architecture hint
            
        Returns:
            Dict mapping original names to formatted display names
        """
        if architecture is None:
            architecture = cls.detect_architecture(layer_names)
        
        mapping = {}
        for layer_name in layer_names:
            layer_type = layer_type_map.get(layer_name) if layer_type_map else None
            display_name = cls.format_layer_name(layer_name, layer_type, architecture)
            mapping[layer_name] = display_name
        
        return mapping
    
    @classmethod
    def get_layer_category(cls, layer_name: str, layer_type: Optional[str] = None) -> str:
        """
        Get the high-level category of a layer.
        
        Returns:
            Category: 'Attention', 'Cross-Attention', 'MLP', 'Normalization', 'Activation', 
                     'Embedding', 'Convolution', 'Pooling', 'Dropout', 'Linear', 
                     'Recurrent', 'SE', 'Other'
        """
        role = cls._identify_layer_role(layer_name, layer_type)
        
        if 'Attn' in role and 'Cross' not in role:
            return 'Attention'
        elif 'CrossAttn' in role:
            return 'Cross-Attention'
        elif 'MLP' in role:
            return 'MLP'
        elif 'Norm' in role:
            return 'Normalization'
        elif role in ['GELU', 'ReLU', 'SiLU', 'Tanh', 'Sigmoid', 'Softmax']:
            return 'Activation'
        elif 'Embedding' in role or 'Embed' in role:
            return 'Embedding'
        elif 'Conv' in role:
            return 'Convolution'
        elif 'Pool' in role:
            return 'Pooling'
        elif 'Dropout' in role:
            return 'Dropout'
        elif 'Linear' in role or 'Classifier' in role or 'LM-Head' in role or 'Pooler' in role:
            return 'Linear'
        elif 'LSTM' in role or 'GRU' in role:
            return 'Recurrent'
        elif 'SE-' in role:
            return 'SE'
        else:
            return 'Other'


def format_layer_wise_display(layer_wise_data: Dict, layer_type_map: Optional[Dict[str, str]] = None,
                              show_original: bool = False) -> Dict[str, Tuple[str, str]]:
    """
    Format layer-wise data for display with clear, readable names.
    
    Args:
        layer_wise_data: Dict of layer names to tensors/values
        layer_type_map: Optional mapping of layer names to module types
        show_original: If True, include original name in output
        
    Returns:
        Dict mapping original names to (display_name, category) tuples
    """
    layer_names = list(layer_wise_data.keys())
    formatter = LayerNameFormatter()
    
    # Detect architecture
    architecture = formatter.detect_architecture(layer_names)
    
    # Create display mapping
    display_mapping = formatter.create_display_mapping(layer_names, layer_type_map, architecture)
    
    # Add categories
    result = {}
    for original_name in layer_names:
        display_name = display_mapping[original_name]
        category = formatter.get_layer_category(original_name, 
                                                layer_type_map.get(original_name) if layer_type_map else None)
        
        if show_original:
            display_name = f"{display_name} ({original_name})"
        
        result[original_name] = (display_name, category)
    
    return result
