# Examples Overview

InterpSuite ships runnable example scripts in the [`examples/`](https://github.com/Lexsi-Labs/interpsuite/tree/main/examples) folder and hosted Colab notebooks. Every example uses the same `ExplanationRun` API.


## Runnable Scripts

The `examples/` directory contains standalone scripts you can run after installing InterpSuite. They are grouped into task folders; paths below are relative to `examples/`:

| Script | What it shows |
|---|---|
| `quickstart/00_modality_quickstart.py` | Minimal end-to-end run, no large downloads |
| `quickstart/01_text_classification_bert.py` | Token-level relevance on BERT |
| `quickstart/02_image_classification_vgg.py` | Pixel-level relevance on VGG |
| `quickstart/03_generation_gpt2.py` | Prompt-token relevance for next-token prediction |
| `evaluation/04_evaluation_save_and_targets.py` | `resolve_target_spec`, evaluation, and save options |
| `evaluation/06_evaluation_system_test.py` | Full evaluation panel (sanity, faithfulness, stability) |
| `analysis/05_layer_wise_save.py` | Layer-wise relevance + chunked artifact storage |
| `analysis/09_bert_query_showcase.py` | `InterpQuery` / `MultiMethodBundle` / consensus |
| `analysis/10_vgg_query_showcase.py` | Query layer adapted to CNNs |
| `analysis/11_generation_query_showcase.py` | Sequential generation + per-head analysis |
| `analysis/12_generation_attribution.py` | Native source-to-target generation attribution |
| `analysis/15_multi_method_agreement.py` | Multi-method agreement and disagreement zones |
| `pruning/16_calibration_dataset_sweep.py` | `CalibrationRunner` dataset aggregation |
| `pruning/21_dataset_neuron_importance.py` | Dataset-level prunable neuron importance |
| `scale/08_multi_model_sweep.py` | `ModelSweep` fingerprints across architectures |
| `scale/17_scaling_and_storage.py` | Scaling functions + round-trip storage |

Run any script directly:

```bash
python examples/quickstart/01_text_classification_bert.py
```


## Colab Notebooks

Hosted Colab notebooks cover DLBacktrace, LRP, and Integrated Gradients across text classification, image classification, generation, and method comparisons. See [Colab Notebooks](notebooks.md) for the full list.

## Next Steps

- [Colab Notebooks](notebooks.md): hosted notebooks
- [Quick Start](../getting-started/quickstart.md): run your first attribution locally
