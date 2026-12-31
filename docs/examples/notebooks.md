# Colab Notebooks

All 25 notebooks use the same `ExplanationRun` API. The Colab sources live in [`examples/colab/`](https://github.com/Lexsi-Labs/InterpSuite/tree/main/examples/colab). Each notebook installs InterpSuite, loads a model, and runs attribution end-to-end.

## Example Notebook Outputs

Running the comparison and generation notebooks produces aligned visual outputs across LRP, Integrated Gradients, and DLBacktrace:

<figure markdown>
  ![Pixel maps from LRP, Integrated Gradients and DLBacktrace for a VGG16 prediction](../assets/example-image.png)
  <figcaption>Vision comparison (VGG16, predicted class "palace"): Input, LRP, Integrated Gradients, and DLBacktrace.</figcaption>
</figure>

<figure markdown>
  ![Token scores from LRP, Integrated Gradients and DLBacktrace for the next token of Qwen3-0.6B](../assets/example-tokens.png)
  <figcaption>Next-token generation comparison on Qwen3-0.6B (prompt "The Eiffel Tower is located in the city of", next token "Paris").</figcaption>
</figure>

<figure markdown>
  ![Normalized 3-method token score heatmap on Qwen3-0.6B](../assets/example-dlbacktrace-generation.png)
  <figcaption>Normalized per-token attribution matrix comparing LRP, Integrated Gradients, and DLBacktrace in the same canonical space.</figcaption>
</figure>


## DLBacktrace

| Task | Model | Open |
|---|---|---|
| Text Classification | BERT | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lexsi-Labs/InterpSuite/blob/main/examples/colab/DLB_BERT_textclassification_colab.ipynb) |
| Image Classification | VGG19 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lexsi-Labs/InterpSuite/blob/main/examples/colab/DLB_VGG_imageclassification_colab.ipynb) |
| Text Generation | Qwen3-0.6B | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lexsi-Labs/InterpSuite/blob/main/examples/colab/DLB_Qwen3-0.6B_textgeneration_colab.ipynb) |


## LRP

| Task | Model | Open |
|---|---|---|
| Text Classification | BERT | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lexsi-Labs/InterpSuite/blob/main/examples/colab/LRP_BERT_textclassification_colab.ipynb) |
| Image Classification | VGG16 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lexsi-Labs/InterpSuite/blob/main/examples/colab/LRP_VGG_imageclassification_colab.ipynb) |
| Text Generation | GPT-2 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lexsi-Labs/InterpSuite/blob/main/examples/colab/LRP_GPT2_textgeneration_colab.ipynb) |
| Text Generation | LLaMA 3.2-1B | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lexsi-Labs/InterpSuite/blob/main/examples/colab/LRP_Llama3.2-1B_textgeneration_colab.ipynb) |
| Text Generation | Gemma3-4B | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lexsi-Labs/InterpSuite/blob/main/examples/colab/LRP_Gemma3-4B_textgeneration_colab.ipynb) |


## Integrated Gradients

| Task | Model | Open |
|---|---|---|
| Text Classification | BERT | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lexsi-Labs/InterpSuite/blob/main/examples/colab/IG_BERT_textclassification_colab.ipynb) |
| Image Classification | VGG16 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lexsi-Labs/InterpSuite/blob/main/examples/colab/IG_VGG_imageclassification_colab.ipynb) |
| Text Generation | GPT-2 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lexsi-Labs/InterpSuite/blob/main/examples/colab/IG_GPT2_textgeneration_colab.ipynb) |
| Text Generation | LLaMA 3.2-1B | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lexsi-Labs/InterpSuite/blob/main/examples/colab/IG_Llama3.2-1B_textgeneration_colab.ipynb) |
| Text Generation | Gemma3-4B | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lexsi-Labs/InterpSuite/blob/main/examples/colab/IG_Gemma3-4B_textgeneration_colab.ipynb) |
| Text Generation (2026 model) | Qwen3.5-4B | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lexsi-Labs/InterpSuite/blob/main/examples/colab/IG_Qwen3.5-4B_textgeneration_colab.ipynb) |


## Sequential Generation

| Notebook | Model | Open |
|---|---|---|
| GenerationAttributor (Multi-Token) | GPT-2 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lexsi-Labs/InterpSuite/blob/main/examples/colab/GenerationAttributor_GPT2_colab.ipynb) |
| LRP Sequential Generation | LLaMA 3.2-1B | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lexsi-Labs/InterpSuite/blob/main/examples/colab/LRP_Llama3.2-1B_sequential_generation_colab.ipynb) |
| IG Sequential Generation | LLaMA 3.2-1B | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lexsi-Labs/InterpSuite/blob/main/examples/colab/IG_Llama3.2-1B_sequential_generation_colab.ipynb) |


## Analysis & Dataset-Scale Neuron Importance

| Notebook | Model | Open |
|---|---|---|
| Layer-Neuron Analysis | BERT | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lexsi-Labs/InterpSuite/blob/main/examples/colab/LayerNeuronAnalysis_BERT_colab.ipynb) |
| Neuron Importance Scoring | BERT (SST-2) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lexsi-Labs/InterpSuite/blob/main/examples/colab/ImportanceScorer_BERT_SST2_colab.ipynb) |
| LRP Neuron Importance (WikiText) | LLaMA 3.2-1B | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lexsi-Labs/InterpSuite/blob/main/examples/colab/LRP_Llama3.2-1B_wikitext_neuron_importance_colab.ipynb) |
| IG Neuron Importance (WikiText) | LLaMA 3.2-1B | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lexsi-Labs/InterpSuite/blob/main/examples/colab/IG_Llama3.2-1B_wikitext_neuron_importance_colab.ipynb) |
| DLBacktrace Neuron Importance (WikiText) | LLaMA 3.2-1B | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lexsi-Labs/InterpSuite/blob/main/examples/colab/DLB_Llama3.2-1B_wikitext_neuron_importance_colab.ipynb) |


## Method Comparison

| Notebook | Model | Open |
|---|---|---|
| LRP · IG · DLBacktrace: Text Classification | BERT | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lexsi-Labs/InterpSuite/blob/main/examples/colab/COMPARISON_LRP_IG_DLB_TextClassification_colab.ipynb) |
| LRP · IG · DLBacktrace: Image Classification | VGG16 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lexsi-Labs/InterpSuite/blob/main/examples/colab/COMPARISON_LRP_IG_DLB_ImageClassification_colab.ipynb) |
| All Methods End-to-End (Evaluation, Agreement, Storage) | BERT (SST-2) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lexsi-Labs/InterpSuite/blob/main/examples/colab/ALL_METHODS_BERT_comparison_colab.ipynb) |


## Installation in a Notebook

Each notebook installs InterpSuite with the CUDA index URL:

```python
!pip install --extra-index-url https://download.pytorch.org/whl/cu126 \
    git+https://github.com/Lexsi-Labs/InterpSuite.git@main
```

Notebooks that use gated models (e.g. LLaMA, Gemma) require a Hugging Face token. Set `HF_TOKEN` in the notebook before loading the model.


## Next Steps

- [Examples Overview](overview.md): runnable local scripts
- [Quick Start](../getting-started/quickstart.md): the same workflow, explained
