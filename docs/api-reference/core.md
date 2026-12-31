# Core API

The run contract, its output objects, generation config, and target specifications.


## ExplanationRun

The experimental unit that bundles model, inputs, target, method, and seed.

::: interpsuite.core.run.ExplanationRun
    options:
      show_root_heading: false
      members:
        - __init__
        - execute
        - batch_execute


## RawOutput

The immutable, method-native output. Hosts all layer-wise analysis methods.

::: interpsuite.core.output.RawOutput
    options:
      show_root_heading: false
      members:
        - get_neuron_scores
        - get_prunable_neuron_scores
        - get_output_neuron_scores
        - get_layer_scores
        - get_layer_relevance
        - list_layers
        - print_layer_wise_info_compact
        - print_layer_wise_summary
        - get_layer_wise_input_only
        - get_layer_wise_generated_only
        - get_layer_wise_full_context


## CanonicalOutput

The standardized, cross-comparable projection.

::: interpsuite.core.output.CanonicalOutput
    options:
      show_root_heading: false
      members:
        - to_numpy
        - view


## GenerationConfig

Configuration for sequential (multi-token) attribution.

::: interpsuite.core.generation.GenerationConfig
    options:
      show_root_heading: false


## Target Specifications

All targets implement the `TargetSpec` interface.

::: interpsuite.core.target.LogitTarget

::: interpsuite.core.target.ContrastiveTarget

::: interpsuite.core.target.MaxLogitTarget

::: interpsuite.core.target.GenerationTarget

::: interpsuite.core.target.LogProbTarget

::: interpsuite.core.target.SpanLossTarget

::: interpsuite.core.target.RefusalMarginTarget

::: interpsuite.core.target.resolve_target_spec


## ResourceMonitor

`execute()` returns `resource_usage` produced by the `ResourceMonitor`. Its fields:

| Field | Description |
|---|---|
| `duration_sec` | Wall-clock seconds for the explanation pass |
| `peak_cpu_ram_gb` | Larger of the process RSS at the start and at the end of the pass (GB); not sampled in between |
| `peak_gpu_vram_gb` | Peak VRAM allocated during the pass (GB, delta from start; excludes model weights loaded before the run) |
| `examples_per_sec` | Throughput in examples/sec (`None` if not computed) |
| `tokens_per_sec` | Throughput in tokens/sec (`None` if not computed) |
| `vram_note` | Clarifies what `peak_gpu_vram_gb` measures |

When a run is saved, the manifest's resource usage additionally records `storage_mb` and `storage_bytes`.
