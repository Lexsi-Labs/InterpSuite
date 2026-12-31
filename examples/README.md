# Examples

Runnable scripts that exercise InterpSuite end to end, grouped by task. Install the
library first (`pip install -e .` from the repo root), then run a script from the
repo root:

```bash
python examples/quickstart/01_text_classification_bert.py
```

Most scripts download their model from the Hugging Face Hub on first run. The
LLaMA examples (13, 19, 20) load gated models and need a Hugging Face token
(set `HF_TOKEN`). File names keep their original numbers.

## quickstart/

First run for each task.

| File | Purpose |
|---|---|
| `00_modality_quickstart.py` | Minimal run on a tiny model with no large downloads; shows the unified API and the modality registry |
| `01_text_classification_bert.py` | Token-level relevance for the predicted class on BERT (SST-2) |
| `02_image_classification_vgg.py` | Pixel-level relevance for the predicted class on VGG16 (CIFAR-10 images) |
| `03_generation_gpt2.py` | Prompt-token relevance for the next-token prediction on GPT-2 |

## evaluation/

| File | Purpose |
|---|---|
| `04_evaluation_save_and_targets.py` | Evaluation metrics, save options, and target spec resolution (`resolve_target_spec`, `run_evaluation`, `ArtifactManager`) |
| `06_evaluation_system_test.py` | Runs every evaluation metric: deletion and insertion curves, seed stability, numeric validity, sensitivity |

## analysis/

| File | Purpose |
|---|---|
| `05_layer_wise_save.py` | Layer-wise relevance with LRP, saving only requested layers, and chunked storage |
| `09_bert_query_showcase.py` | BERT sentiment with the query layer (`InterpQuery`, `MultiMethodBundle`, `CalibrationRunner`, `ModelSummary`) |
| `10_vgg_query_showcase.py` | VGG16 with the query layer: spatial and channel shapes, channel ranking, a two-model sweep |
| `11_generation_query_showcase.py` | GPT-2 sequential generation attribution, the `src_tgt` helpers, and per-head attention analysis |
| `12_generation_attribution.py` | `GenerationAttributor` source-to-target matrices with IG, Saliency, attention, and value zeroing |
| `13_llama_factual_recall.py` | Factual recall on Llama-3.1-8B: which prompt positions and attention heads carry the attribution |
| `14_instruction_tuning_shift.py` | Compares IG fingerprints of Qwen2.5-0.5B and its instruction-tuned version by cosine similarity |
| `15_multi_method_agreement.py` | Agreement between Saliency, IG, LRP, and Gradient x Input (Spearman, Jaccard, disagreement zones) |

## pruning/

| File | Purpose |
|---|---|
| `07_interp_aware_pruning.py` | Interpretability-aware pruning of VGG16 on CIFAR-10: score filters, keep the top-K per layer, measure accuracy before and after |
| `16_calibration_dataset_sweep.py` | Dataset-wide calibration with `CalibrationRunner`: reduce modes, per-layer and per-neuron rankings |
| `21_dataset_neuron_importance.py` | LRP over the SST-2 validation set, aggregated to per-neuron scores for prunable layers; writes `neuron_importance.pt` |
| `pruning_quantization_example.py` | Uses layer-wise relevance for neuron-level pruning and layer-level quantization |

## scale/

| File | Purpose |
|---|---|
| `08_multi_model_sweep.py` | Multi-model attribution sweep: a `ModelSummary` and fingerprint per model, compared by cosine similarity |
| `17_scaling_and_storage.py` | Scaling functions (minmax, absolute, percentile) and a save/load round trip with `ArtifactManager` |
| `19_llama_benchmark.py` | Method benchmark on Llama-3.1-8B: IG, LRP, and DLBacktrace on the same prompts, with runtime and memory |
| `20_llama_3b_benchmark.py` | The same benchmark on Llama-3.2-3B |
| `22_multi_model_check.py` | Runs explanations across model families (GPT-2, Qwen2.5, BERT, RoBERTa, DeBERTa; MoE and multimodal are optional) |

## cli/

| File | Purpose |
|---|---|
| `18_cli_workflow.md` | Pointer to the Command Line guide, with two commands to try |
| `config_multi_method_agreement.yaml` | Example config for `interpsuite run --config <file>`: several methods on one input |
| `config_with_stability_evaluation.yaml` | Example config with seed stability evaluation |
| `config_calibration_sweep.yaml` | One LRP run on BERT SST-2 through the CLI; its `calibration:` block lists the `CalibrationRunner` arguments and the CLI does not read it |

## Other files

| File | Purpose |
|---|---|
| `verify_installation.py` | Checks the imports and prints whether DLBacktrace can run on the machine |
| `colab/` | 25 runnable Google Colab `.ipynb` notebooks (plus `.py` exports) covering LRP, Integrated Gradients, DLBacktrace, sequential generation, dataset-scale neuron importance, Qwen3.5-4B, and multi-method comparisons; full launch index in [`docs/examples/notebooks.md`](../docs/examples/notebooks.md) |
