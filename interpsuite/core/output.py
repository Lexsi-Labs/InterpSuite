from dataclasses import dataclass, field
from typing import Dict, Any, Optional
import torch
import numpy as np
from interpsuite.core.layer_naming import LayerNameFormatter, format_layer_wise_display

@dataclass(frozen=True)
class RawOutput:
    """
    Immutable container for method-native attribution outputs.
    Preserves exactly what the method returned without modification.
    """
    values: Any  # Any shape/type as returned by the method
    method_name: str
    target_scalar_value: Optional[float]  # None if method does not operate on a scalar
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def print_all_relevance_info(self):
        """
        Print detailed relevance information from DLBacktrace.
        
        Only available for DLBacktrace method outputs.
        Calls the underlying DLBacktrace context's print_all_relevance_info() method.
        
        Raises:
            AttributeError: If not a DLBacktrace output or context not available
        """
        if self.method_name != "DLBacktrace":
            raise AttributeError(
                f"print_all_relevance_info() is only available for DLBacktrace outputs. "
                f"Got method: {self.method_name}"
            )
        
        dlbacktrace_context = self.metadata.get("dlbacktrace_context")
        if dlbacktrace_context is None:
            raise AttributeError(
                "DLBacktrace context not found in metadata. "
                "This may be an older run that doesn't include the context."
            )
        
        dlbacktrace_context.print_all_relevance_info()
    
    def print_layer_wise_info(self, show_neuron_detail: bool = False):
        """
        Print detailed layer-wise relevance information for LRP/IG methods.
        
        Shows both contribution values and raw relevance statistics for each layer.
        Only available for methods that compute layer-wise analysis.
        
        For sequential attribution (multi-token generation), shows layer-wise info
        for each generated token.
        
        Args:
            show_neuron_detail: If True, also show neuron-level tensor details
        
        Raises:
            AttributeError: If layer-wise data not available
        """
        # Check for sequential layer-wise data first
        if 'sequential_layer_wise' in self.metadata and self.metadata['sequential_layer_wise']:
            self._print_sequential_layer_wise_info()
            return
        
        # Single-token layer-wise data
        if 'layer_wise_relevance' not in self.metadata:
            raise AttributeError(
                f"Layer-wise information not available for {self.method_name}. "
                f"Set return_layer_wise=True in method config."
            )
        
        layer_wise_rel = self.metadata['layer_wise_relevance']
        layer_wise_neuron = self.metadata.get('layer_wise_neuron_relevance', {})
        layer_wise_raw = self.metadata.get('layer_wise_raw_relevance', {})
        layer_info = self.metadata.get('layer_conservation_info', {})
        
        print("=" * 80)
        print(f"LAYER-WISE ANALYSIS ({self.method_name})")
        print("=" * 80)
        print(f"\nLayers with relevance tensors: {len(layer_wise_rel)}")
        print(f"All hooked layers: {self.metadata.get('all_layers', len(layer_wise_rel))}")
        
        if self.metadata.get('interpretation_note'):
            print(f"\nNote: {self.metadata['interpretation_note']}")
        
        print("\n" + "-" * 80)
        print("LAYER DETAILS")
        print("-" * 80)
        
        for layer_name in layer_wise_rel.keys():
            contribution = layer_wise_rel[layer_name]
            
            print(f"\n{layer_name}:")
            print(f"  Contribution shape: {contribution.shape}")
            
            if layer_name in layer_info:
                info = layer_info[layer_name]
                print(f"  Contribution total: {info['total']:.6f}")
                print(f"  Contribution mean:  {info['mean']:.6f}")
                print(f"  Contribution std:   {info['std']:.6f}")
            
            # Show neuron-level detail if requested
            if show_neuron_detail and layer_name in layer_wise_neuron:
                neuron_tensor = layer_wise_neuron[layer_name]
                print(f"  Neuron-level shape: {neuron_tensor.shape}")
                print(f"  Neuron-level total: {neuron_tensor.sum().item():.6f}")
                print(f"  Neuron-level mean:  {neuron_tensor.mean().item():.6f}")
                print(f"  Neuron-level std:   {neuron_tensor.std().item():.6f}")
                print(f"  Neuron-level min:   {neuron_tensor.min().item():.6f}")
                print(f"  Neuron-level max:   {neuron_tensor.max().item():.6f}")
            
            if layer_name in layer_wise_raw:
                raw_rel = layer_wise_raw[layer_name]
                print(f"  Raw relevance shape: {raw_rel.shape}")
                print(f"  Raw relevance total: {raw_rel.sum().item():.6f}")
                print(f"  Raw relevance mean:  {raw_rel.mean().item():.6f}")
                print(f"  Raw relevance std:   {raw_rel.std().item():.6f}")
                print(f"  Raw relevance min:   {raw_rel.min().item():.6f}")
                print(f"  Raw relevance max:   {raw_rel.max().item():.6f}")
        
        print("\n" + "=" * 80)
    
    def _print_sequential_layer_wise_info(self):
        """Print layer-wise information for sequential attribution (multi-token generation)."""
        sequential_data = self.metadata['sequential_layer_wise']
        
        if not sequential_data:
            print("=" * 80)
            print(f"SEQUENTIAL LAYER-WISE ANALYSIS ({self.method_name})")
            print("=" * 80)
            print("\nNo layer-wise data available for sequential generation.")
            print("This may occur if:")
            print("  1. return_layer_wise=False in method config")
            print("  2. Layer-wise collection failed for all steps")
            print("=" * 80)
            return
        
        print("=" * 80)
        print(f"SEQUENTIAL LAYER-WISE ANALYSIS ({self.method_name})")
        print("=" * 80)
        print(f"\nTotal generation steps: {len(sequential_data)}")
        print(f"Generated tokens: {[step['token_text'] for step in sequential_data]}")
        
        # Get layer names from first step
        if sequential_data:
            layer_names = list(sequential_data[0]['layer_wise_relevance'].keys())
            print(f"Total layers per step: {len(layer_names)}")
            
            # Check if we have metadata about input/generated split
            has_split_info = 'input_token_count' in sequential_data[0]
            if has_split_info:
                print(f"Input tokens: {sequential_data[0]['input_token_count']}")
                print(f"Context grows: step 0 = {sequential_data[0]['context_length']} tokens, "
                      f"step {len(sequential_data)-1} = {sequential_data[-1]['context_length']} tokens")
            
            # Note about shape variation
            print(f"\n Note: Tensor shapes grow with context (input + generated tokens)")
            print(f"   This is expected and correct for autoregressive generation.")
        
        print("\n" + "-" * 80)
        print("PER-STEP LAYER-WISE DETAILS")
        print("-" * 80)
        
        for step_data in sequential_data:
            step = step_data['step']
            token_text = step_data['token_text']
            layer_wise_rel = step_data['layer_wise_relevance']
            layer_wise_raw = step_data.get('layer_wise_raw_relevance', {})
            layer_info = step_data.get('layer_conservation_info', {})
            
            # Get context info
            context_length = step_data.get('context_length', 'unknown')
            input_count = step_data.get('input_token_count', 'unknown')
            generated_count = step_data.get('generated_token_count', 'unknown')
            
            print(f"\n{'='*80}")
            print(f"STEP {step}: Generated Token '{token_text}' (ID: {step_data['token_id']})")
            print(f"Context: {input_count} input + {generated_count} generated = {context_length} total")
            print(f"{'='*80}")
            
            for layer_name in layer_wise_rel.keys():
                contribution = layer_wise_rel[layer_name]
                
                print(f"\n  {layer_name}:")
                
                if isinstance(contribution, torch.Tensor):
                    print(f"    Contribution shape: {contribution.shape}")
                    # Show split if available
                    if isinstance(input_count, int) and contribution.ndim >= 2:
                        print(f"      Positions 0-{input_count-1}: input tokens")
                        if generated_count > 0:
                            print(f"      Positions {input_count}-{context_length-1}: generated tokens")
                else:
                    print(f"    Contribution type: {type(contribution).__name__}")
                
                if layer_info and layer_name in layer_info:
                    info = layer_info[layer_name]
                    print(f"    Contribution total: {info['total']:.6f}")
                    print(f"    Contribution mean:  {info['mean']:.6f}")
                    print(f"    Contribution std:   {info['std']:.6f}")
                
                if layer_wise_raw and layer_name in layer_wise_raw:
                    raw_rel = layer_wise_raw[layer_name]
                    if isinstance(raw_rel, torch.Tensor):
                        print(f"    Raw relevance shape: {raw_rel.shape}")
                        print(f"    Raw relevance total: {raw_rel.sum().item():.6f}")
                        print(f"    Raw relevance mean:  {raw_rel.mean().item():.6f}")
                        print(f"    Raw relevance std:   {raw_rel.std().item():.6f}")
        
        print("\n" + "=" * 80)
        print("SEQUENTIAL LAYER-WISE ANALYSIS COMPLETE")
        print("=" * 80)
    
    def get_layer_wise_input_only(self, step_idx: int):
        """
        Get layer-wise contributions for INPUT tokens only at a specific step.
        
        Useful for comparing with single-token attribution or focusing on input influence.
        
        Args:
            step_idx: Generation step index (0-based)
            
        Returns:
            Dict mapping layer names to input-only tensors
            
        Raises:
            AttributeError: If sequential layer-wise data not available
            IndexError: If step_idx out of range
        """
        if 'sequential_layer_wise' not in self.metadata or not self.metadata['sequential_layer_wise']:
            raise AttributeError(
                f"Sequential layer-wise information not available for {self.method_name}. "
                f"Set return_layer_wise=True in method config for sequential generation."
            )
        
        sequential_data = self.metadata['sequential_layer_wise']
        if step_idx < 0 or step_idx >= len(sequential_data):
            raise IndexError(f"Step index {step_idx} out of range [0, {len(sequential_data)-1}]")
        
        step_data = sequential_data[step_idx]
        n_input = step_data.get('input_token_count')
        
        if n_input is None:
            raise ValueError("Step data missing 'input_token_count' metadata")
        
        # Extract input portion from each layer
        input_only = {}
        for layer_name, tensor in step_data['layer_wise_relevance'].items():
            if isinstance(tensor, torch.Tensor) and tensor.ndim >= 2:
                input_only[layer_name] = tensor[:, :n_input]
            else:
                input_only[layer_name] = tensor
        
        return input_only
    
    def get_layer_wise_generated_only(self, step_idx: int):
        """
        Get layer-wise contributions for GENERATED tokens only at a specific step.
        
        Useful for analyzing autoregressive dependencies.
        
        Args:
            step_idx: Generation step index (0-based)
            
        Returns:
            Dict mapping layer names to generated-only tensors
            
        Raises:
            AttributeError: If sequential layer-wise data not available
            IndexError: If step_idx out of range
            ValueError: If no generated tokens at this step
        """
        if 'sequential_layer_wise' not in self.metadata or not self.metadata['sequential_layer_wise']:
            raise AttributeError(
                f"Sequential layer-wise information not available for {self.method_name}. "
                f"Set return_layer_wise=True in method config for sequential generation."
            )
        
        sequential_data = self.metadata['sequential_layer_wise']
        if step_idx < 0 or step_idx >= len(sequential_data):
            raise IndexError(f"Step index {step_idx} out of range [0, {len(sequential_data)-1}]")
        
        step_data = sequential_data[step_idx]
        n_input = step_data.get('input_token_count')
        n_generated = step_data.get('generated_token_count', 0)
        
        if n_input is None:
            raise ValueError("Step data missing 'input_token_count' metadata")
        
        if n_generated == 0:
            raise ValueError(f"Step {step_idx} has no generated tokens yet")
        
        # Extract generated portion from each layer
        generated_only = {}
        for layer_name, tensor in step_data['layer_wise_relevance'].items():
            if isinstance(tensor, torch.Tensor) and tensor.ndim >= 2:
                generated_only[layer_name] = tensor[:, n_input:]
            else:
                generated_only[layer_name] = tensor
        
        return generated_only
    
    def get_layer_wise_full_context(self, step_idx: int):
        """
        Get layer-wise contributions for FULL context (input + generated) at a specific step.
        
        This is the complete data as computed by the method.
        
        Args:
            step_idx: Generation step index (0-based)
            
        Returns:
            Dict mapping layer names to full context tensors
            
        Raises:
            AttributeError: If sequential layer-wise data not available
            IndexError: If step_idx out of range
        """
        if 'sequential_layer_wise' not in self.metadata or not self.metadata['sequential_layer_wise']:
            raise AttributeError(
                f"Sequential layer-wise information not available for {self.method_name}. "
                f"Set return_layer_wise=True in method config for sequential generation."
            )
        
        sequential_data = self.metadata['sequential_layer_wise']
        if step_idx < 0 or step_idx >= len(sequential_data):
            raise IndexError(f"Step index {step_idx} out of range [0, {len(sequential_data)-1}]")
        
        return sequential_data[step_idx]['layer_wise_relevance']
    
    def get_neuron_scores(self, aggregate: str = 'sum'):
        """
        Get per-neuron/filter importance scores.
        
        Aggregates layer-wise neuron relevance across batch and sequence/spatial dimensions
        to produce one score per neuron/filter for each layer.
        
        Args:
            aggregate: Aggregation mode (`'sum'`, `'mean'`, `'max'`,
                `'signed_sum'`, `'signed_mean'`, `'signed_max'`).
                Unsigned modes aggregate absolute relevance; `'signed_*'`
                preserves direction (positive pushes the target scalar up,
                negative pushes it down, e.g., separating refusal-promoting
                from compliance-promoting rows).

        Returns:
            dict: Mapping `{layer_name: Tensor[neurons/filters]}`.

        Example:
            ```python
            scores = raw.get_neuron_scores()
            # BERT Q projection: scores['bert.encoder.layer.0.attention.self.query'] -> Tensor[768]
            # VGG conv layer: scores['features.0'] -> Tensor[64]
            ```
        
        Raises:
            AttributeError: If layer-wise neuron relevance not available
        """
        if 'layer_wise_neuron_relevance' not in self.metadata:
            raise AttributeError(
                f"Neuron-level relevance not available for {self.method_name}. "
                f"Set return_layer_wise=True in method config."
            )
        
        neuron_rel = self.metadata['layer_wise_neuron_relevance']
        layer_type_map = self.metadata.get('layer_type_map', {})
        neuron_scores = {}
        
        for layer_name, layer_rel in neuron_rel.items():
            # layer_rel shapes:
            # - Transformers: [batch, seq_len, hidden_dim]  → keep dim -1 (hidden)
            # - CNN Conv2d:   [batch, channels, H, W]       → keep dim 1 (channels)
            # - Linear:       [batch, neurons]              → keep dim -1 (neurons)
            
            # 'signed_*' aggregates keep the sign of the relevance; the plain
            # aggregates reduce absolute relevance.
            _signed = aggregate.startswith('signed_')
            _agg = aggregate[len('signed_'):] if _signed else aggregate
            abs_rel = layer_rel if _signed else layer_rel.abs()
            layer_type = layer_type_map.get(layer_name, '')
            # Hugging Face 'Conv1D' (GPT-2 family) is a Linear layer with transposed weights: its output is
            # [batch, seq, neurons], so it is NOT a convolution (dim 1 would be the token position).
            is_conv = ('Conv' in layer_type and layer_type != 'Conv1D') or abs_rel.dim() == 4

            if abs_rel.dim() == 4 or (is_conv and abs_rel.dim() >= 3):
                # CNN: keep channel dim (dim 1), reduce batch + spatial (0, 2, 3...)
                reduce_dims = tuple(d for d in range(abs_rel.dim()) if d != 1)
                if _agg == 'sum':
                    scores = abs_rel.sum(dim=reduce_dims)
                elif _agg == 'mean':
                    scores = abs_rel.mean(dim=reduce_dims)
                elif _agg == 'max':
                    out = abs_rel
                    for d in sorted(reduce_dims, reverse=True):
                        out = out.max(dim=d).values
                    scores = out
                else:
                    raise ValueError(f"Unknown aggregate method: {aggregate}")
            elif abs_rel.dim() >= 2:
                # Transformer/Linear: keep last dim (hidden/neurons), reduce all others
                reduce_dims = tuple(range(abs_rel.dim() - 1))
                if _agg == 'sum':
                    scores = abs_rel.sum(dim=reduce_dims)
                elif _agg == 'mean':
                    scores = abs_rel.mean(dim=reduce_dims)
                elif _agg == 'max':
                    out = abs_rel
                    for _ in range(len(reduce_dims)):
                        out = out.max(dim=0).values
                    scores = out
                else:
                    raise ValueError(f"Unknown aggregate method: {aggregate}")
            else:
                scores = abs_rel
            
            neuron_scores[layer_name] = scores
        
        return neuron_scores

    def get_prunable_neuron_scores(self, aggregate: str = 'sum') -> dict:
        """
        Get per-neuron importance scores for pruning-relevant layers only.

        Filters `get_neuron_scores()` to keep only weight-bearing layers
        (Linear, Conv2d, Conv1d, Conv3d, Embedding) — the layers that can
        actually be structurally pruned. Non-parametric layers (ReLU,
        LayerNorm, Dropout, Pooling, etc.) are excluded.

        Works for all three methods (LRP, IG, DLBacktrace) and all three
        tasks (text-classification, image-classification, generation).
        Requires return_layer_wise=True in method config.

        Returns:
            Dict mapping layer names to 1D neuron/filter scores.
            Format: {'layer_name': Tensor[neurons]}

        Example:
            >>> scores = raw.get_prunable_neuron_scores()
            >>> torch.save(scores, 'neuron_importance.pt')
        """
        if 'layer_wise_neuron_relevance' not in self.metadata:
            raise AttributeError(
                f"Prunable neuron scores not available for {self.method_name}. "
                f"Set return_layer_wise=True in method config."
            )

        all_scores = self.get_neuron_scores(aggregate=aggregate)
        layer_type_map = self.metadata.get('layer_type_map', {})

        # All weight-bearing layer types that can be structurally pruned
        _PRUNABLE_TYPES = {
            'Linear',                          # transformer attention + MLP, classifier
            'Conv1d', 'Conv2d', 'Conv3d',      # CNN filters
            'Conv1D',                          # HuggingFace GPT-2 style
            'Embedding',                       # token/position embeddings
        }

        prunable = {}
        for layer_name, scores in all_scores.items():
            layer_type = layer_type_map.get(layer_name, '')
            if layer_type in _PRUNABLE_TYPES:
                prunable[layer_name] = scores
            # No fallback for unknown types — avoids including non-prunable layers

        return prunable

    def get_output_neuron_scores(self, aggregate: str = 'sum', model=None,
                                 layer_filter: str = 'prunable') -> dict:
        """
        Get per-neuron output importance scores for neuron-level pruning.

        For LRP and IG: delegates to get_prunable_neuron_scores() or
        get_neuron_scores() depending on layer_filter, since they store
        output activations directly.

        For DLBacktrace: all_wt stores INPUT activations. This function
        uses the FX graph structure to resolve output activations:
          - Prunable layers (Linear, Conv*, Embedding): BFS through graph
            children to find the child whose all_wt slice matches
            weight.shape[0], then sum across all matching children.
          - Shape-preserving leaf layers (SiLU, ReLU, GELU, etc.): these
            have exactly 1 FX node per module path (confirmed from data),
            and input shape == output shape, so all_wt[node] is used directly.
          - Container types (LlamaAttention, LlamaDecoderLayer, etc.) and
            types with multiple FX nodes per path are excluded — they cannot
            be assigned a single meaningful output tensor.

        Args:
            aggregate: 'sum' (default), 'mean', or 'max'
            model: Optional nn.Module for output channel verification of
                   prunable layers via weight.shape[0].
            layer_filter: 'prunable' (default) — Linear, Conv*, Embedding only.
                          'all' — also includes single-node-per-path leaf types
                          (SiLU, ReLU, GELU, Tanh, LayerNorm, etc.) that have
                          a clean 1:1 mapping between FX node and module path.

        Returns:
            Dict mapping layer names to 1D output-channel scores.
            Format: {'layer_name': Tensor[output_neurons]}
        """
        if 'layer_wise_neuron_relevance' not in self.metadata:
            raise AttributeError(
                f"Output neuron scores not available for {self.method_name}. "
                f"Set return_layer_wise=True in method config."
            )

        if self.method_name != 'DLBacktrace':
            # LRP and IG store output activations directly
            if layer_filter == 'all':
                return self.get_neuron_scores(aggregate=aggregate)
            else:
                return self.get_prunable_neuron_scores(aggregate=aggregate)

        import numpy as np
        import re

        # Prunable: weight-bearing layers that can be structurally pruned.
        # Output channel count verified via weight.shape[0] + child BFS.
        _PRUNABLE_TYPES = {
            'Linear', 'Conv1d', 'Conv2d', 'Conv3d', 'Conv1D', 'Embedding',
        }

        # Shape-preserving leaf types: input shape == output shape, so
        # all_wt[node] IS the output relevance directly — no child search needed.
        # Only types confirmed to have exactly 1 FX node per unique module path
        # are included here (verified from data: SiLU=1.0, ReLU=1.0, etc.).
        # LlamaRMSNorm is excluded: 8 FX nodes per path (internal ops of RMSNorm).
        # LlamaMLP is excluded: it's a container (gate+up+down), not a leaf op.
        _SHAPE_PRESERVING_LEAF_TYPES = {
            'SiLU', 'ReLU', 'ReLU6', 'LeakyReLU', 'GELU', 'Tanh', 'Sigmoid',
            'Hardswish', 'Hardsigmoid', 'Mish',
        }

        dlb_context = self.metadata.get("dlbacktrace_context")
        all_wt = getattr(dlb_context, 'all_wt', None) if dlb_context else None
        fx_map = getattr(dlb_context, 'fx_node_to_module', {}) if dlb_context else {}

        if not all_wt or not fx_map:
            return self.get_prunable_neuron_scores(aggregate=aggregate)

        def _normalize_path(path: str) -> str:
            # Only strip the .slice(...)._modules. notation from DLB FX paths.
            # Do NOT strip model.model. or llama.model. prefixes — the wrapper
            # attribute chain must be preserved for _get_module to traverse correctly.
            # e.g. LlamaWrapper: model_llama.model.model.layers.15.mlp.down_proj
            #   raw path: model.model.layers.slice(...)._modules.15.mlp.down_proj
            #   after strip: model.model.layers.15.mlp.down_proj  traversable
            path = re.sub(r'\.slice\([^)]*\)\._modules\.', '.', path)
            return path

        def _get_module(m, name: str):
            """Walk model by dotted path. Returns None if not found."""
            obj = m
            for part in name.split('.'):
                obj = getattr(obj, part, None)
                if obj is None:
                    return None
            return obj

        def _expected_out(path: str):
            """
            Return the expected output channel/neuron count for the layer at path,
            or None if model not provided or layer not found.
            weight.shape[0] = output dim for Conv2d, Conv1d, Conv3d, Linear, Conv1D.
            Embedding: weight.shape[0] = vocab size (num embeddings), shape[1] = dim.
            For Embedding we want shape[1] (embedding dim) as the "output" per token.
            """
            if model is None:
                return None
            module = _get_module(model, path)
            if module is None or not hasattr(module, 'weight'):
                return None
            import torch.nn as nn
            if isinstance(module, nn.Embedding):
                return int(module.weight.shape[1])  # embedding_dim
            return int(module.weight.shape[0])  # output channels/neurons

        def _raw_to_1d(rel_np, agg):
            """Convert a raw all_wt entry to 1D tensor. Returns None on failure."""
            try:
                t = torch.from_numpy(np.array(rel_np, dtype='float32')).abs()
            except (ValueError, TypeError):
                # Text model: list of per-token 1D arrays → [1, seq_len, hidden]
                try:
                    t = torch.from_numpy(
                        np.stack([np.array(x, dtype='float32') for x in rel_np])
                    ).unsqueeze(0).abs()
                except Exception:
                    return None
            if t.dim() == 4:   # [batch, C, H, W] → [C]
                if agg == 'sum':   return t.sum(dim=(0, 2, 3))
                elif agg == 'max': return t.amax(dim=(0, 2, 3))
                else:              return t.mean(dim=(0, 2, 3))
            elif t.dim() == 3: # [batch, seq, hidden] → [hidden]
                if agg == 'sum':   return t.sum(dim=(0, 1))
                elif agg == 'max': return t.amax(dim=(0, 1))
                else:              return t.mean(dim=(0, 1))
            elif t.dim() == 2: # [batch, neurons] → [neurons]
                if agg == 'sum':   return t.sum(dim=0)
                elif agg == 'max': return t.amax(dim=0)
                else:              return t.mean(dim=0)
            else:
                return t.flatten()

        def _channel_count(rel_np) -> int:
            """
            Return the channel/neuron count of a raw all_wt entry without full conversion.
            4D [batch,C,H,W] → shape[1]; 3D [batch,seq,hidden] → shape[2];
            2D [batch,N] → shape[1]; inhomogeneous list → last dim of first element.
            Returns -1 on failure.
            """
            try:
                arr = np.array(rel_np, dtype='float32')
                if arr.ndim == 4:
                    return int(arr.shape[1])
                elif arr.ndim == 3:
                    return int(arr.shape[2])
                elif arr.ndim >= 2:
                    return int(arr.shape[1])
                else:
                    return int(arr.shape[0])
            except (ValueError, TypeError):
                try:
                    first = np.array(rel_np[0], dtype='float32')
                    return int(first.shape[-1])
                except Exception:
                    return -1

        all_wt_keys = list(all_wt.keys())  # kept for reference; not used in BFS approach

        # Use the FX graph for child/parent traversal — more reliable than
        # node_io which may have incomplete output_children for large models.
        graph = getattr(dlb_context, 'graph', None)
        node_io_dlb = getattr(dlb_context, 'node_io', {})

        def _get_children_dlb(node_name):
            if graph is not None and node_name in graph.nodes:
                return graph.nodes[node_name].get('children', [])
            if node_io_dlb and node_name in node_io_dlb:
                return node_io_dlb[node_name].get('output_children', [])
            return []

        def _get_parents_dlb(node_name):
            if graph is not None and node_name in graph.nodes:
                return graph.nodes[node_name].get('parents', [])
            if node_io_dlb and node_name in node_io_dlb:
                return node_io_dlb[node_name].get('input_sources', [])
            return []

        def _is_data_input_dlb(src_name):
            """Weight/bias placeholders are not data inputs."""
            if node_io_dlb and src_name in node_io_dlb:
                lt = node_io_dlb[src_name].get('layer_type', '')
                ln = node_io_dlb[src_name].get('layer_name', '')
                if lt in ('Weight', 'Bias', 'bn_running_mean', 'bn_running_var',
                          'bn_num_batches_tracked'):
                    return False
                if ln == 'Dynamic_Size':
                    return False
                return True
            # Name-based fallback for weight/bias placeholders
            lower = src_name.lower()
            return not any(k in lower for k in (
                'weight', 'bias', 'running_mean', 'running_var',
                'num_batches', 'embeddings_token_type', 'embeddings_position_ids'
            ))

        def _get_slice_for_parent(child_name, parent_name):
            """
            Extract the all_wt slice for parent_name from child_name's entry.
            Mirrors DLB's _eval_get_relevance_from_child:
              - all_wt[child] is ndarray → return it if parent is the sole data input
              - all_wt[child] is list    → return the slice at parent's data-input index
            """
            if child_name not in all_wt:
                return None
            rel = all_wt[child_name]
            parents = _get_parents_dlb(child_name)

            slot = 0
            data_input_idx = -1
            for src in parents:
                if _is_data_input_dlb(src):
                    if src == parent_name:
                        data_input_idx = slot
                        break
                    slot += 1
                elif src == parent_name:
                    return None  # parent is a weight/bias

            if data_input_idx == -1:
                return None

            if isinstance(rel, list):
                if data_input_idx < len(rel) and rel[data_input_idx] is not None:
                    try:
                        return np.array(rel[data_input_idx], dtype='float32')
                    except Exception:
                        return None
                return None
            elif isinstance(rel, np.ndarray):
                return rel.astype('float32') if data_input_idx == 0 else None
            return None

        def _find_output_slices(node_name, expected_ch, max_depth=3):
            """
            BFS through FX graph children to find all_wt slices whose channel
            count matches expected_ch. Returns list of matching numpy arrays.
            Sums across all matching children — mirrors DLB's evaluation loop
            which does: R_out += _eval_get_relevance_from_child(child, node).

            For text models, slices may have variable seq_len across children
            (e.g. [seq_a, hidden] vs [seq_b, hidden]). In that case we reduce
            each slice to 1D [hidden] via _raw_to_1d before summing, so shapes
            are always compatible.
            """
            from collections import deque
            visited = set()
            queue = deque()
            for c in _get_children_dlb(node_name):
                queue.append((c, 1, node_name))

            slices = []
            while queue:
                child, depth, parent = queue.popleft()
                if child in visited:
                    continue
                visited.add(child)

                s = _get_slice_for_parent(child, parent)
                if s is not None:
                    ch = int(s.shape[-1]) if s.ndim >= 2 else int(s.shape[0])
                    # For CNN: channel dim is 1 not last
                    if s.ndim == 4:
                        ch = int(s.shape[1])
                    if ch == expected_ch:
                        slices.append(s)
                        continue  # don't recurse past a matched child

                if depth < max_depth:
                    for nc in _get_children_dlb(child):
                        if nc not in visited:
                            queue.append((nc, depth + 1, child))

            return slices

        def _combine_slices(slices, agg):
            """
            Combine a list of numpy slice arrays into a single 1D tensor.
            Handles variable seq_len across slices (text models) by reducing
            each to 1D first, then summing the 1D vectors.
            """
            if not slices:
                return None
            if len(slices) == 1:
                return _raw_to_1d(slices[0], agg)
            # Check if all slices have the same shape — if so, sum as arrays
            shapes = [s.shape for s in slices]
            if len(set(shapes)) == 1:
                combined = np.sum(slices, axis=0)
                return _raw_to_1d(combined, agg)
            # Variable shapes (text model variable seq_len): reduce each to 1D then sum
            tensors_1d = [_raw_to_1d(s, agg) for s in slices]
            tensors_1d = [t for t in tensors_1d if t is not None]
            if not tensors_1d:
                return None
            result = tensors_1d[0].clone()
            for t in tensors_1d[1:]:
                if t.shape == result.shape:
                    result = result + t
            return result

        result = {}
        for node_name, rel_np in all_wt.items():
            info = fx_map.get(node_name)
            if not info or not isinstance(info, tuple) or len(info) < 2:
                continue

            path, type_str = info[0], info[1]
            if not path or path == 'model' or path == '':
                continue

            type_name = type_str.rsplit('.', 1)[-1] if isinstance(type_str, str) else ''

            is_prunable = type_name in _PRUNABLE_TYPES
            is_shape_preserving = type_name in _SHAPE_PRESERVING_LEAF_TYPES

            # Skip types we can't handle
            if not is_prunable and not is_shape_preserving:
                continue

            # When layer_filter='prunable', skip shape-preserving types
            if layer_filter == 'prunable' and not is_prunable:
                continue

            normalized_path = _normalize_path(path)
            scores = None

            if is_prunable:
                # Prunable layers: need output channel resolution via child BFS
                expected = _expected_out(normalized_path)

                if expected is None:
                    # No model provided — use current node directly
                    scores = _raw_to_1d(rel_np, aggregate)
                else:
                    # Check current node first (same-channel layers: q_proj, o_proj)
                    curr_ch = _channel_count(rel_np)
                    if curr_ch == expected:
                        scores = _raw_to_1d(rel_np, aggregate)
                    else:
                        # BFS through FX graph children for matching output slices
                        # Sum across all matching children (mirrors DLB's R_out loop)
                        slices = _find_output_slices(node_name, expected)
                        if slices:
                            scores = _combine_slices(slices, aggregate)

            else:
                # Shape-preserving leaf (SiLU, ReLU, etc.):
                # all_wt[node] stores relevance for this node's data input,
                # which has the same shape as the output (shape-preserving).
                # Use directly — no child search needed.
                scores = _raw_to_1d(rel_np, aggregate)

            if scores is not None:
                if normalized_path in result:
                    if result[normalized_path].shape == scores.shape:
                        result[normalized_path] = result[normalized_path] + scores
                else:
                    result[normalized_path] = scores

        return result
    
    def get_layer_scores(self, aggregate: str = 'sum'):
        """
        Get per-layer importance scores.
        
        Aggregates layer-wise relevance across all dimensions to produce
        one scalar score per layer for ranking layer importance.
        
        Args:
            aggregate: Aggregation method ('sum', 'mean', 'max')
        
        Returns:
            dict: Mapping `{layer_name: float}` of scalar importance scores.

        Example:
            ```python
            scores = raw.get_layer_scores()
            sorted_layers = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            ```
        
        Raises:
            AttributeError: If layer-wise relevance not available
        """
        if 'layer_wise_relevance' not in self.metadata:
            raise AttributeError(
                f"Layer-wise relevance not available for {self.method_name}. "
                f"Set return_layer_wise=True in method config."
            )
        
        layer_rel = self.metadata['layer_wise_relevance']
        layer_scores = {}
        
        for layer_name, layer_values in layer_rel.items():
            # Aggregate over ALL dimensions to get scalar
            abs_values = layer_values.abs()
            
            if aggregate == 'sum':
                score = abs_values.sum().item()
            elif aggregate == 'mean':
                score = abs_values.mean().item()
            elif aggregate == 'max':
                score = abs_values.max().item()
            else:
                raise ValueError(f"Unknown aggregate method: {aggregate}")
            
            layer_scores[layer_name] = score
        
        return layer_scores
    
    def get_layer_relevance(self, layer_name: str, raw: bool = False):
        """
        Get relevance values for a specific layer.
        
        Args:
            layer_name: Name of the layer (e.g., 'bert.encoder.layer.0')
            raw: If True, return raw relevance values. If False, return contribution values.
        
        Returns:
            torch.Tensor: Relevance values for the specified layer
            
        Raises:
            AttributeError: If layer-wise data not available
            KeyError: If layer_name not found
        """
        if 'layer_wise_relevance' not in self.metadata:
            raise AttributeError(
                f"Layer-wise information not available for {self.method_name}. "
                f"Set return_layer_wise=True in method config."
            )
        
        if raw:
            layer_wise_data = self.metadata.get('layer_wise_raw_relevance', {})
            if not layer_wise_data:
                raise AttributeError(
                    f"Raw relevance not available. Only contribution values are stored."
                )
        else:
            layer_wise_data = self.metadata['layer_wise_relevance']
        
        if layer_name not in layer_wise_data:
            available = list(layer_wise_data.keys())
            raise KeyError(
                f"Layer '{layer_name}' not found. Available layers: {available[:5]}..."
            )
        
        return layer_wise_data[layer_name]
    
    def list_layers(self):
        """
        List all layers with layer-wise relevance data.
        
        Returns:
            list: Layer names
            
        Raises:
            AttributeError: If layer-wise data not available
        """
        if 'layer_wise_relevance' not in self.metadata:
            raise AttributeError(
                f"Layer-wise information not available for {self.method_name}. "
                f"Set return_layer_wise=True in method config."
            )
        
        return list(self.metadata['layer_wise_relevance'].keys())
    
    def print_layer_wise_info_compact(self):
        """
        Print layer-wise information in compact format (DLBacktrace style).
        
        Shows each layer with shape and SIGNED sum in a concise format.
        The sum shows the signed contribution (positive = pushes toward prediction,
        negative = pushes away from prediction).
        
        Format:
        [layer_name] shape: (...), sum: +X.XXXX or -X.XXXX
        
        For sequential generation, shows aggregated signed sums across all steps.
        
        Note: For pruning/quantization, use get_neuron_scores() or get_layer_scores()
              which return ABSOLUTE values for importance ranking.
        
        Raises:
            AttributeError: If layer-wise data not available
        """
        # Check for sequential layer-wise data first
        if 'sequential_layer_wise' in self.metadata and self.metadata['sequential_layer_wise']:
            self._print_sequential_compact()
            return
        
        # Single-token layer-wise data
        if 'layer_wise_relevance' not in self.metadata:
            raise AttributeError(
                f"Layer-wise information not available for {self.method_name}. "
                f"Set return_layer_wise=True in method config."
            )
        
        layer_wise_rel = self.metadata['layer_wise_relevance']
        layer_wise_neuron = self.metadata.get('layer_wise_neuron_relevance', {})
        layer_type_map = self.metadata.get('layer_type_map', {})
        if not layer_wise_neuron:
            raise AttributeError(
                "Compact view requires 'layer_wise_neuron_relevance' and does not use fallback. "
                "Run with return_layer_wise=True and a method/backend that provides neuron-level tensors."
            )
        
        print("=" * 80)
        print(f"LAYER-WISE ANALYSIS - Compact View ({self.method_name})")
        print("=" * 80)
        print(f"\nLayers with neuron relevance tensors: {len(layer_wise_neuron)}")
        print(f"All hooked layers: {self.metadata.get('all_layers', len(layer_wise_neuron))}")
        print("\nFormat: [label] original_layer_name: shape: (dimensions), sum: signed_contribution")
        print("Note: Sum shows signed values (+ pushes toward prediction, - pushes away)")
        print("      Label shows layer type for quick reference (e.g., L8.Attn-Q = Layer 8 Attention Query)")
        print("-" * 80)
        
        # Create display mapping from neuron-level layer set
        display_info = format_layer_wise_display(layer_wise_neuron, layer_type_map, show_original=False)
        
        # Sort by original layer name for consistent output
        sorted_layers = sorted(layer_wise_neuron.keys())
        
        for layer_name in sorted_layers:
            # Get display name and category
            display_name, category = display_info[layer_name]
            
            tensor = layer_wise_neuron[layer_name]
            
            # Compute signed sum for interpretation
            total = tensor.sum().item()
            
            # Display with label + original name (show sign explicitly)
            print(f"[{display_name}] {layer_name}: shape: {tuple(tensor.shape)}, sum: {total:+.4f}")
        
        print("=" * 80)
    
    def print_layer_wise_summary(self):
        """
        Print comprehensive layer-wise summary with all information needed for
        pruning and quantization analysis.
        
        Shows:
        1. Overview statistics
        2. Top contributing layers (sorted by absolute magnitude, showing signed values)
        3. Layer type breakdown
        4. Data access guide
        
        The top layers are ranked by ABSOLUTE contribution (magnitude) but display
        SIGNED values to show direction (+ toward prediction, - away from prediction).
        
        For programmatic access to importance scores for pruning/quantization,
        use get_neuron_scores() or get_layer_scores() which return absolute values.
        
        Raises:
            AttributeError: If layer-wise data not available
        """
        # Check for sequential layer-wise data
        if 'sequential_layer_wise' in self.metadata and self.metadata['sequential_layer_wise']:
            self._print_sequential_summary()
            return
        
        # Single-token layer-wise data
        if 'layer_wise_relevance' not in self.metadata:
            raise AttributeError(
                f"Layer-wise information not available for {self.method_name}. "
                f"Set return_layer_wise=True in method config."
            )
        
        layer_wise_rel = self.metadata['layer_wise_relevance']
        layer_wise_neuron = self.metadata.get('layer_wise_neuron_relevance', {})
        layer_info = self.metadata.get('layer_conservation_info', {})
        
        # Overview Statistics
        print("Overview:")
        print(f"  Layers with relevance tensors: {len(layer_wise_rel)}")
        print(f"  Linear/Conv/Embedding layers: {self.metadata.get('linear_layers', 'N/A')}")
        print(f"  All hooked layers: {self.metadata.get('all_layers', len(layer_wise_rel))}")
        
        # Top Contributing Layers
        # Compute signed sums for display, but sort by absolute values
        layer_contributions = []
        for layer_name in layer_wise_rel.keys():
            # Get neuron-level data if available (more detailed)
            if layer_name in layer_wise_neuron:
                tensor = layer_wise_neuron[layer_name]
            else:
                tensor = layer_wise_rel[layer_name]
            
            # Compute SIGNED sum for display
            signed_sum = tensor.sum().item()
            layer_contributions.append((layer_name, signed_sum))
        
        # Sort by ABSOLUTE value for ranking
        layer_contributions.sort(key=lambda x: abs(x[1]), reverse=True)
        
        print("\nTop 10 layers by absolute contribution:")
        print("(Sorted by magnitude, showing signed values for interpretation)")
        for i, (layer_name, total) in enumerate(layer_contributions[:10], 1):
            # Get shape info
            if layer_name in layer_wise_neuron:
                shape = tuple(layer_wise_neuron[layer_name].shape)
            else:
                shape = tuple(layer_wise_rel[layer_name].shape)
            print(f"  {i:2d}. {layer_name:<50} {total:>+12.6f}  {shape}")
        
        # Layer Type Breakdown
        print("\nLayer type breakdown:")
        layer_type_map = self.metadata.get('layer_type_map', {})
        
        if layer_type_map:
            # Use formatted layer names with categories
            display_info = format_layer_wise_display(layer_wise_rel, layer_type_map, show_original=False)
            
            # Group by category
            categories = {}
            for layer_name in layer_wise_rel.keys():
                _, category = display_info[layer_name]
                if category not in categories:
                    categories[category] = []
                categories[category].append(layer_name)
            
            # Display counts by category
            for category in sorted(categories.keys()):
                print(f"{category}: {len(categories[category])} layers")
        else:
            # Fallback: Categorize by layer name patterns
            layer_types = {}
            for layer_name in layer_wise_rel.keys():
                # Categorize by layer type
                if 'linear' in layer_name.lower() or 'dense' in layer_name.lower():
                    layer_type = 'Linear'
                elif 'conv' in layer_name.lower():
                    layer_type = 'Convolution'
                elif 'embedding' in layer_name.lower():
                    layer_type = 'Embedding'
                elif 'norm' in layer_name.lower():
                    layer_type = 'Normalization'
                elif 'attention' in layer_name.lower():
                    layer_type = 'Attention'
                else:
                    layer_type = 'Other'
                
                if layer_type not in layer_types:
                    layer_types[layer_type] = []
                layer_types[layer_type].append(layer_name)
            
            for layer_type, layers in sorted(layer_types.items()):
                print(f"{layer_type}: {len(layers)} layers")
        
        # Data Access Guide
        print("\nData access guide:")
        print("Access layer-wise data programmatically using this RawOutput object:")
        print("")
        print("# Get per-neuron importance scores (aggregated over batch/sequence)")
        print("neuron_scores = raw_layerwise.get_neuron_scores()")
        print("# Returns: {'layer_name': Tensor[neurons], ...}")
        print("")
        print("# Get per-layer importance scores (aggregated over everything)")
        print("layer_scores = raw_layerwise.get_layer_scores()")
        print("# Returns: {'layer_name': float, ...}")
        print("")
        print("# Access full neuron-level tensors (for detailed analysis)")
        print("neuron_data = raw_layerwise.metadata['layer_wise_neuron_relevance']")
        print("# Example: neuron_data['features.0']  # Replace with actual layer name")
        print("")
        print("# List all tracked layers")
        print("layers = raw_layerwise.list_layers()")
        print("")
        print("# Get specific layer data (replace 'features.0' with actual layer name)")
        print("layer_contrib = raw_layerwise.get_layer_relevance('features.0', raw=False)")
        print("layer_raw = raw_layerwise.get_layer_relevance('features.0', raw=True)")
    
    def _print_sequential_compact(self):
        """Print compact output for sequential generation (aggregated across steps)."""
        sequential_data = self.metadata['sequential_layer_wise']
        
        if not sequential_data:
            print("=" * 80)
            print(f"LAYER-WISE ANALYSIS - Compact Format ({self.method_name})")
            print("=" * 80)
            print("\nNo layer-wise data available for sequential generation.")
            print("=" * 80)
            return
        
        print("=" * 80)
        print(f"LAYER-WISE ANALYSIS - Compact Format ({self.method_name})")
        print("=" * 80)
        print(f"\nTotal generation steps: {len(sequential_data)}")
        print(f"Generated tokens: {[step['token_text'] for step in sequential_data]}")
        
        first_step_neuron = sequential_data[0].get('layer_wise_neuron_relevance')
        if not first_step_neuron:
            raise AttributeError(
                "Sequential compact view requires 'layer_wise_neuron_relevance' per step "
                "and does not use fallback."
            )
        # Use neuron-level layer set from step 0 as the canonical display set.
        layer_names = list(first_step_neuron.keys())
        print(f"Layers with neuron relevance tensors: {len(layer_names)}")
        print(f"All hooked layers: {self.metadata.get('all_layers', len(layer_names))}")
        
        print("\nAggregated Layer Information (summed across all steps):")
        print("-" * 60)
        
        # Aggregate across all steps
        layer_totals = {}
        layer_shapes = {}
        
        for step_data in sequential_data:
            layer_wise_neuron = step_data.get('layer_wise_neuron_relevance')
            if not layer_wise_neuron:
                continue
            
            for layer_name in layer_names:
                if layer_name not in layer_wise_neuron:
                    continue
                tensor = layer_wise_neuron[layer_name]
                
                # Accumulate total
                if layer_name not in layer_totals:
                    layer_totals[layer_name] = 0.0
                    layer_shapes[layer_name] = tensor.shape
                
                layer_totals[layer_name] += tensor.sum().item()
        
        # Print in DLBacktrace style (sorted by layer name)
        for layer_name in sorted(layer_names):
            display_name = layer_name.replace('.', '_')
            total = layer_totals[layer_name]
            shape = layer_shapes[layer_name]
            
            print(f"[{display_name}] shape: {tuple(shape)} (varies), sum: {total:+.4f}")
        
        print("\n" + "=" * 80)
        print("Note: Shapes vary across steps due to growing context.")
        print("      Sums show signed values aggregated across all generation steps.")
        print("=" * 80)
    
    def _print_sequential_summary(self):
        """Print comprehensive summary for sequential generation (aggregated across steps)."""
        sequential_data = self.metadata['sequential_layer_wise']
        
        if not sequential_data:
            print("\n" + "="*80)
            print("LAYER-WISE SUMMARY (Sequential Generation)")
            print("="*80)
            print("\nNo layer-wise data available for sequential generation.")
            print("="*80)
            return
        
        print("\n" + "="*80)
        print(f"LAYER-WISE SUMMARY (Sequential Generation - {self.method_name})")
        print("="*80)
        
        # Get layer names from first step
        first_step = sequential_data[0]
        layer_names = list(first_step['layer_wise_relevance'].keys())
        layer_type_map = first_step.get('layer_type_map', {})
        
        # Overview Statistics
        print("\nOverview:")
        print(f"  Total generation steps: {len(sequential_data)}")
        print(f"  Layers with relevance tensors: {len(layer_names)}")
        print(f"  Linear/Conv/Embedding layers: {self.metadata.get('linear_layers', 'N/A')}")
        print(f"  All hooked layers: {self.metadata.get('all_layers', len(layer_names))}")
        
        # Aggregate layer contributions across all steps
        layer_totals = {}
        layer_shapes = {}
        
        for step_data in sequential_data:
            layer_wise_neuron = step_data.get('layer_wise_neuron_relevance', {})
            layer_wise_rel = step_data['layer_wise_relevance']
            
            for layer_name in layer_names:
                # Use neuron-level if available
                if layer_wise_neuron and layer_name in layer_wise_neuron:
                    tensor = layer_wise_neuron[layer_name]
                else:
                    tensor = layer_wise_rel[layer_name]
                
                # Accumulate signed sum
                if layer_name not in layer_totals:
                    layer_totals[layer_name] = 0.0
                    layer_shapes[layer_name] = tensor.shape
                
                layer_totals[layer_name] += tensor.sum().item()
        
        # Top Contributing Layers (sorted by absolute value, showing signed)
        layer_contributions = list(layer_totals.items())
        layer_contributions.sort(key=lambda x: abs(x[1]), reverse=True)
        
        print("\nTop 10 layers by absolute contribution (aggregated across all steps):")
        print("(Sorted by magnitude, showing signed values for interpretation)")
        for i, (layer_name, total) in enumerate(layer_contributions[:10], 1):
            shape = layer_shapes[layer_name]
            print(f"  {i:2d}. {layer_name:<50} {total:>+12.6f}  {tuple(shape)}")
        
        # Layer Type Breakdown
        print("\nLayer type breakdown:")
        if layer_type_map:
            # Use formatted layer names with categories
            from interpsuite.core.layer_naming import format_layer_wise_display
            display_info = format_layer_wise_display({name: None for name in layer_names}, layer_type_map, show_original=False)
            
            # Group by category
            categories = {}
            for layer_name in layer_names:
                _, category = display_info[layer_name]
                if category not in categories:
                    categories[category] = []
                categories[category].append(layer_name)
            
            # Display counts by category
            for category in sorted(categories.keys()):
                print(f"  {category}: {len(categories[category])} layers")
        else:
            print("  Layer type information not available")
        
        # Data Access Guide
        print("\nData access guide for sequential generation:")
        print("Access per-step layer-wise data programmatically:")
        print("")
        print("# Access sequential layer-wise data")
        print("sequential_data = raw_layerwise.metadata['sequential_layer_wise']")
        print("print(f'Steps tracked: {len(sequential_data)}')")
        print("")
        print("# Access step 0 neuron-level data")
        print("step_0 = sequential_data[0]")
        print("neuron_data = step_0['layer_wise_neuron_relevance']")
        print("# Example: neuron_data['model.layers.0.self_attn.q_proj']")
        print("")
        print("# Aggregate neuron importance across all steps")
        print("layer_importance = {}")
        print("for step_data in sequential_data:")
        print("    for layer_name, neuron_tensor in step_data['layer_wise_neuron_relevance'].items():")
        print("        if layer_name not in layer_importance:")
        print("            layer_importance[layer_name] = torch.zeros(")
        print("                neuron_tensor.shape[-1],")
        print("                device=neuron_tensor.device,")
        print("                dtype=neuron_tensor.dtype")
        print("            )")
        print("        layer_importance[layer_name] += neuron_tensor.abs().sum(dim=tuple(range(neuron_tensor.dim() - 1)))")
        print("")
        print("# Use aggregated scores for pruning/quantization decisions")
        print("="*80)
    
    def get_parameter_relevance(self, layer_name: str):
        """
        Compute parameter-level relevance (weight and bias) for a specific layer.
        
        This derives parameter relevance from activation-level data, similar to
        what DLBacktrace shows.
        
        Note: This requires the layer to have stored input activations during
        the forward pass. Currently, only output activations are stored, so
        this method will raise an error. To enable this, the LRP backend would
        need to be modified to also store input activations.
        
        Args:
            layer_name: Name of the layer (e.g., 'bert.encoder.layer.0.attention.self.query')
            
        Returns:
            dict with keys:
                - 'weight_relevance': Tensor of shape [output_dim, input_dim] (if layer has weights)
                - 'bias_relevance': Tensor of shape [output_dim] (if layer has bias)
                - 'note': Explanation of what these values represent
                
        Raises:
            AttributeError: If layer-wise data not available or input activations not stored
            NotImplementedError: Currently not implemented (requires input activation storage)
        """
        raise NotImplementedError(
            "Parameter-level relevance computation is not yet implemented.\n\n"
            "This would require storing input activations during the forward pass,\n"
            "which is not currently done to save memory.\n\n"
            "Current implementation stores:\n"
            "  - Output activations (for neuron-level analysis)\n"
            "  - Output gradients (for relevance computation)\n\n"
            "To enable parameter-level relevance, the LRP backend would need to:\n"
            "  1. Store input activations in addition to output activations\n"
            "  2. Compute: weight_relevance = input.T @ output_gradient\n"
            "  3. Compute: bias_relevance = output_gradient.sum(dim=batch_and_seq)\n\n"
            "For now, use:\n"
            "  - raw.metadata['layer_wise_neuron_relevance'] for neuron-level analysis\n"
            "  - raw.get_neuron_scores() for per-neuron importance\n"
            "  - raw.get_layer_scores() for per-layer importance\n\n"
            "Or use DLBacktrace method if you specifically need parameter-level relevance."
        )
    
    # Backward compatibility aliases
    def get_pruning_scores(self, aggregate: str = 'sum'):
        """Alias for get_neuron_scores() for backward compatibility."""
        return self.get_neuron_scores(aggregate=aggregate)
    
    def get_quantization_scores(self, aggregate: str = 'sum'):
        """Alias for get_layer_scores() for backward compatibility."""
        return self.get_layer_scores(aggregate=aggregate)
    
    # Backward compatibility alias for display method
    def print_layer_wise_info_dlbacktrace_style(self):
        """Alias for print_layer_wise_info_compact() for backward compatibility."""
        return self.print_layer_wise_info_compact()
    
    def visualize_dlbacktrace(self, output_path: str = "dlbacktrace_graph", **kwargs):
        """
        Visualize the DLBacktrace computation graph.
        
        Only available for DLBacktrace method outputs.
        Calls the underlying DLBacktrace context's visualize_dlbacktrace() method.
        
        Args:
            output_path: Path prefix for output files
            **kwargs: Additional arguments passed to visualize_dlbacktrace()
                     (e.g., engine_auto_threshold, format, etc.)
        
        Raises:
            AttributeError: If not a DLBacktrace output or context not available
            RuntimeError: If the Graphviz program `dot` is not installed
        """
        if self.method_name != "DLBacktrace":
            raise AttributeError(
                f"visualize_dlbacktrace() is only available for DLBacktrace outputs. "
                f"Got method: {self.method_name}"
            )
        
        dlbacktrace_context = self.metadata.get("dlbacktrace_context")
        if dlbacktrace_context is None:
            raise AttributeError(
                "DLBacktrace context not found in metadata. "
                "This may be an older run that doesn't include the context."
            )
        
        # dl-backtrace draws the graph with the Graphviz program `dot`; without it the call fails deep inside the
        # graphviz package with "No such file or directory: 'dot'". Say what is missing before anything is drawn.
        import shutil
        if shutil.which("dot") is None:
            raise RuntimeError(
                "visualize_dlbacktrace() needs the Graphviz program 'dot', which is not on PATH. Install Graphviz "
                "(for example `apt-get install graphviz`, `conda install graphviz` or `brew install graphviz`; "
                "Colab has it). The attribution itself does not need it."
            )
        dlbacktrace_context.visualize_dlbacktrace(output_path=output_path, **kwargs)

@dataclass(frozen=True)
class CanonicalOutput:
    """
    Standardized, projected attribution output for cross-method comparison.
    
    For classification/image tasks: values is torch.Tensor
    For generation tasks: values may be List[Dict[str, Tensor]] (step-wise structure)

    Two views. ``values`` is the default view, chosen by method-name keyword (gradient-family
    methods are reduced by |.| when channels or embedding dimensions are summed, so e.g. IG is signed on text but a
    magnitude on images). For token and pixel outputs, the projector also stores, for every method:
      signed_values     the signed reduction ("evidence for minus evidence against"); None when the method's output
                        has no meaningful sign (Saliency: a sensitivity; attention weights: never negative)
      magnitude_values  |.| taken before any channel / embedding sum ("how much it matters, for or against")
    ``provenance["default_view"]`` says which of the two ``values`` is. Use ``view("signed")`` or
    ``view("magnitude")`` to compare methods on the same footing.
    """
    values: Any  # Tensor for classification, step-wise structure for generation
    feature_space: str    # "token", "pixel", etc.
    feature_metadata: Dict[str, Any] = field(default_factory=dict)
    provenance: Dict[str, Any] = field(default_factory=dict)  # Details of the projection
    signed_values: Any = None      # signed view (None: no meaningful sign, or not computed)
    magnitude_values: Any = None   # magnitude view (None: not computed, e.g. DLBacktrace or sequential generation)

    def view(self, kind: str = "default"):
        """The attribution map in the requested view: "default" (= values), "signed" or "magnitude"."""
        if kind == "default":
            return self.values
        if kind not in ("signed", "magnitude"):
            raise ValueError(f"view must be 'default', 'signed' or 'magnitude'; got {kind!r}")
        v = self.signed_values if kind == "signed" else self.magnitude_values
        if v is None:
            prov = self.provenance or {}
            reason = prov.get("signed_unavailable_reason") if kind == "signed" else None
            raise ValueError(
                f"No {kind} view for {prov.get('original_method', 'this output')}: "
                + (reason or "not computed for this output (DLBacktrace, sequential generation, or a saved "
                             "output without views)")
            )
        return v

    def to_numpy(self) -> np.ndarray:
        """
        Convert canonical values to numpy array.
        
        Only works for tensor values (classification/image tasks).
        For generation tasks, canonical.values is a step-wise trace structure.
        
        Raises:
            TypeError: If values is not a tensor (e.g., generation task)
        """
        if isinstance(self.values, torch.Tensor):
            # Convert bfloat16 to float32 for numpy compatibility
            values = self.values
            if values.dtype == torch.bfloat16:
                values = values.float()
            return values.detach().cpu().numpy()
        else:
            raise TypeError(
                f"to_numpy() only works for tensor values (classification/image tasks). "
                f"Got {type(self.values).__name__}. "
                f"For generation tasks, access canonical.values directly as a step-wise trace."
            )
