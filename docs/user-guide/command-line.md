# Command Line

Installing the package adds an `interpsuite` command. It runs attribution methods on a Hugging Face sequence
classifier from a YAML config, evaluates the results if asked, and saves them with `ArtifactManager`.

```bash
interpsuite list-methods                                         # the registered method names
interpsuite run --config interpsuite/configs/default_config.yaml # every method in methods.enabled (path in a clone)
interpsuite run -c my_config.yaml -m saliency -m lrp             # only these, if my_config.yaml enables them
```

`--method` / `-m` keeps only the names in `methods.enabled` that match (case-insensitive). It does not add a method:
a name that is not in `methods.enabled` is ignored. The command prints one line per saved run, e.g.
`Saved saliency -> ./interpsuite_artifacts/run-saliency`.

---

## The config file

A full example is `interpsuite/configs/default_config.yaml`. It is in the repository and is installed with the package
(in the `configs` folder of the `interpsuite` package directory); copy it and edit the copy. It enables `saliency` only.
These are the keys the command reads; any other key
(for example `model.precision` or `data.batch_size`) is ignored by the CLI.

```yaml
experiment:
  output_dir: "./interpsuite_artifacts"   # where runs are saved (default shown)
  run_id_prefix: "run"                    # run ids are "<prefix>-<method name>"

model:
  name: "textattack/bert-base-uncased-SST-2"   # any AutoModelForSequenceClassification checkpoint
  device: "cuda"                               # cpu, cuda or auto; cuda falls back to cpu if there is no GPU

task:
  type: "text-classification"
  target_spec: "logit_predicted"          # optional; see Target Specifications. Default: the predicted-class logit

data:
  test_sentences:                         # only the FIRST sentence is explained
    - "This movie is fantastic and I loved every moment!"
  max_length: 128
  true_class: 1                           # needed by targets such as logit_true
  foil_class: 0                           # needed by logit_diff_true_vs_foil

methods:
  enabled: ["saliency", "integrated_gradients", "lrp"]
  integrated_gradients:                   # optional per-method config, passed to the method
    n_steps: 50

evaluation:                               # optional; runs run_evaluation() on each result
  sanity_checks:
    numeric_validity: true
    deletion_curve: true
  faithfulness:
    deletion_steps: 10
  stability:
    enabled: false

storage:
  save_raw_outputs: true                  # false: run and evaluate, save nothing
  attribution_only: false
  save_graph_relevance: false             # DLBacktrace only
  chunk_layer_wise: false

reproducibility:
  seed: 42
```

If `task.target_spec` names a target that cannot be resolved from the config (for example `logit_diff_true_vs_foil`
without `true_class` and `foil_class`), the CLI stops with an error. If `task.target_spec` is omitted, it explains
the predicted-class logit and prints a notice saying so.

## Method names

The CLI accepts these names in `methods.enabled` and `-m`, and also any registry name as listed by
`interpsuite list-methods` (e.g. `IntegratedGradients`):

| CLI name | Method |
|---|---|
| `saliency` | Saliency |
| `grad_input`, `gradient_x_input` | Gradient×Input |
| `integrated_gradients` | Integrated Gradients |
| `lrp` | LRP |
| `dlbacktrace` | DLBacktrace |
| `kernel_shap`, `kernelshap`, `shap` | KernelSHAP |

The per-method config key under `methods:` is the name as written in `enabled`.

## Limits

- The CLI loads the model with `AutoModelForSequenceClassification`, so it runs text classifiers only. For
  generation, images or several inputs, use `ExplanationRun` from Python.
- It explains one input: the first entry of `data.test_sentences`.
- An unknown method name is skipped with a message (`Skip <name>: ...`); the other methods still run.
