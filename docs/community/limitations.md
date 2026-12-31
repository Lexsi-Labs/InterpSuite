# Known Limitations

The limits below are stated on the pages they belong to; this page lists them in one place. Versions refer to InterpSuite 1.0.0 with its pinned dependencies.

## Versions and hardware

- **Pinned versions.** `torch==2.6.0`, `lxt==2.1.0` and `dl-backtrace==0.1.13` are pinned, and `dl-backtrace` pins `transformers` 4.52.3. See [Installation](../getting-started/installation.md).
- **GPUs newer than torch 2.6.0 supports** (RTX 50 series, RTX PRO 6000 Blackwell). A run stops with an error that names the card. The installation page gives an install with torch 2.7.1 for these cards.
- **Models released in 2026** (Gemma 4, LFM2.5, Qwen3.5) cannot be loaded with the pinned `transformers`. With `transformers` 5 installed over the pins, the gradient and perturbation methods run on Qwen3.5 and LFM2.5, but LRP and DLBacktrace cannot be imported, and Integrated Gradients cannot run on Gemma 4 E2B/E4B. Details per family are on [Supported Models](../supported-models.md).

## DLBacktrace

All of these are on the [DLBacktrace page](../methods/dlbacktrace.md#requirements).

- Needs an NVIDIA GPU machine with the CUDA toolkit. It does not run on CPU.
- Needs a float32 model. In our checks it used about three times the weights in GPU memory (Llama-3.2-1B: 5 GB of weights, 16 GB used). Qwen3-8B (30.5 GB of weights) ran out of memory on a 48 GB card.
- One unpadded prompt per run. A padded input that cannot be checked against the model is refused.
- Cannot export Gemma 3 or Phi-4-mini; the run stops with an error that says so.
- On BERT-type classifiers its token scores are weak.
- Scores for decoder-only models computed before 29 December 2026 with default attention on a GPU need a re-run.

## LRP

- **BERT** needs `transformers<=4.53` for the full rules; newer versions use only the LayerNorm rule and warn. See [LRP](../methods/lrp.md#common-issues).
- **Mixture-of-Experts models** are not fully supported: per-token expert routing breaks per-neuron importance aggregation. See [Supported Models](../supported-models.md).
- **`transformers` 5**: LXT 2.1 cannot be imported, so LRP on transformers does not run.
- **CNNs** need two settings that are not set for you: the input range of a normalised image, and a Zennit canonizer for models with BatchNorm or skip connections. With the defaults a ResNet map is concentrated on a few pixels and its relevance doubles at every skip connection; both cases give a `RuntimeWarning`. Zennit has no canonizer for MobileNetV2 or EfficientNet, and their relevance was inflated in the same check. See [LRP](../methods/lrp.md#backends).

## Evaluation and run records

- **Faithfulness metrics follow the model's prediction, not the run's target.** Deletion and insertion measure the confidence of the predicted class, and leave-one-out the predicted class or next token. For a contrastive margin, a class other than the predicted one or a refusal margin they test a different quantity from the one that was explained.
- **DLBacktrace explains the predicted class.** For text classification a `LogitTarget` with a class index chooses the class; for image classification the class index is not used. Any other scalar target is not used, and a `RuntimeWarning` says so.
- **`peak_cpu_ram_gb`** is the larger of the process memory at the start and at the end of the run. The library does not sample during the run, so a short-lived allocation is missed. The GPU figure is the true peak.
- **The manifest records what it is given.** Library versions and the input hash are filled in automatically. The seed, target and method configuration are recorded by the CLI; through the Python API the caller passes them to `RunManifest`. The model's numerical precision is not recorded.
- **CLI targets.** A config with no `task.target_spec` explains the logit of the predicted class and prints a line saying so. A target that cannot be resolved stops the run. `logit_diff_true_vs_foil` uses the predicted class as its positive class when the config gives no `true_class`.
- **Comparing DLBacktrace with LRP or IG per neuron.** DLBacktrace's per-layer scores are indexed by a layer's inputs, those of LRP and IG by its outputs. `CalibrationRunner` converts them; `InterpQuery` and `MultiMethodBundle` do not, so a three-method bundle can pair vectors of different length.
- **Chunked storage** moves the per-neuron dictionary out of the main artifact. The other per-layer dictionaries of a run, and the tensors of a sequential run, stay in it.

## Other methods and targets

- **Integrated Gradients.** The scores do not always add up to f(input) - f(baseline): on Llama-3.2-1B the gap stayed near 10% and on Qwen3-8B at 43 to 90% from the EOS start. Check the sum; see [Integrated Gradients](../methods/integrated-gradients.md).
- **Attention Weights** needs a model that returns attention weights (load it with `attn_implementation="eager"`).
- **KernelSHAP** costs one forward pass per coalition; see [its cost](../methods/kernel-shap.md).
- **`SpanLossTarget`** is not usable through `ExplanationRun`. See [Target Specifications](../user-guide/target-specifications.md#span-and-qa-tasks).
- **Inputs with both text and image** are not supported.

## Saved runs

- `input_hash` in manifests saved before the input-hash fix was computed from the scores and does not identify the input. See the [release notes](../release-notes.md).
