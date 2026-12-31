# Sparse Autoencoder Features

A single neuron often responds to several unrelated things. A **sparse autoencoder (SAE)** rewrites one layer's activation as a handful of active **features** out of many (24,576 for the public GPT-2 small SAEs), each usually closer to one concept. `interpsuite.sae` loads published SAEs, attaches them to a layer, and lets LRP, Integrated Gradients and DLBacktrace score their features through `get_neuron_importance`. It does not train SAEs.

```python
from interpsuite import get_neuron_importance
from interpsuite.sae import SAE, attach_sae, sae_quality
```

The four steps are: load the SAE, check that it fits your model, attach it and score its features, and (optionally) switch features off to see what they do.

---

## 1. Load an SAE

```python
sae = SAE.from_pretrained("jbloom/GPT2-Small-SAEs-Reformatted", "blocks.6.hook_resid_pre",
                          center_input=True)
```

| Call | What you give it |
|---|---|
| `SAE.from_pretrained(repo_id, sae_id, revision=None, **options)` | A Hugging Face repo and the SAE's folder in it. SAELens layout (`<sae_id>/cfg.json` + `<sae_id>/sae_weights.safetensors`) or Gemma Scope layout (`<sae_id>/params.npz`, JumpReLU). |
| `SAE.from_file(path, cfg=None, **options)` | A `.safetensors`, `.pt` / `.pth` or `.npz` file with `W_enc`, `b_enc`, `W_dec`, `b_dec` (and `threshold` for JumpReLU). A SAELens `cfg.json` next to the file, or `cfg=`, is read too. |
| `SAE(W_enc, b_enc, W_dec, b_dec, **options)` | The weights themselves: `W_enc (d_in, d_sae)`, `b_enc (d_sae,)`, `W_dec (d_sae, d_in)`, `b_dec (d_in,)`. |

Options:

| Option | Default | Meaning |
|---|---|---|
| `activation` | `"relu"` | `"relu"` or `"jumprelu"` (needs `threshold`, shape `(d_sae,)`: a feature is on only above it). |
| `subtract_b_dec` | `True` | Encode `x - b_dec` (SAELens' `apply_b_dec_to_input`). |
| `center_input` | `False` | Subtract each activation's mean before encoding. Needed for SAEs trained on TransformerLens activations with `center_writing_weights=True` (TransformerLens' default for GPT-2) when they are used on a Hugging Face model, such as the GPT-2 SAEs above. |

Loaded SAEs read `activation` and `subtract_b_dec` from their config. A Gemma Scope file (`params.npz`, no `cfg.json`) loads with `subtract_b_dec=False`, because Gemma Scope encodes `x @ W_enc + b_enc`. An architecture other than `standard` (ReLU) or `jumprelu` raises `NotImplementedError` instead of loading as ReLU. `center_input` is always up to you, so check it in step 2. `sae.d_in` and `sae.d_sae` give the layer width and the number of features.

---

## 2. Check that it fits your model

An SAE is trained for one model and one layer. Before using its features, check that it describes your model's layer well:

```python
texts = [...]                                         # a few dozen ordinary texts
batches = [tok(t, return_tensors="pt") for t in texts]  # on the model's device
print(sae_quality(model, sae, "transformer.h.6", batches))
```

| Key | Meaning | Good value |
|---|---|---|
| `variance_explained` | How much of the activation the SAE reconstructs | close to 1 (about 0.99 for the GPT-2 SAE above) |
| `mean_l0` | Active features per token | tens, not hundreds |
| `active_fraction` | Share of features active at least once | – |
| `kl_replace` | How much the model's output changes when the layer is replaced by the SAE's reconstruction | small (well below 1) |

A strongly negative `variance_explained` means the wrong layer, the wrong `where`, or a missing `center_input=True`. Without `center_input=True`, the GPT-2 SAE above scores far below zero on Hugging Face GPT-2.

---

## 3. Attach it and score its features

```python
data = [(tok(t, return_tensors="pt"), 0) for t in texts]   # (inputs, label); the label is ignored for generation

with attach_sae(model, sae, at="transformer.h.6", where="input") as h:
    imp = get_neuron_importance(model, data, method="LRP", task_type="generation")   # "LRP", "IntegratedGradients" or "DLBacktrace"
    scores = h.feature_scores(imp)        # Tensor[d_sae]: one score per feature
    top = scores.topk(20).indices         # the 20 most important features
```

`attach_sae(model, sae, at, where="input", name="sae", mode="observe")`:

| Argument | Meaning |
|---|---|
| `model` | Your model. |
| `sae` | The loaded SAE. |
| `at` | Name of the submodule, e.g. `"transformer.h.6"` (see `model.named_modules()`). |
| `where` | `"input"` (default) or `"output"` of that submodule. GPT-2's `blocks.6.hook_resid_pre` is the input of `transformer.h.6`. |
| `mode` | `"observe"` (default): the model computes exactly what it computes without the SAE, values and gradients; the SAE runs on the side. `"replace"`: the model runs on the SAE's reconstruction. |
| `name` | The SAE is registered as `<at>.<name>`; its features are the units of `<at>.<name>.encoder` (`h.feature_layer`). |

The features receive the gradient that the layer receives, so `get_neuron_importance` (methods: LRP, Integrated Gradients or DLBacktrace) scores them like the neurons of one more Linear layer (the SAE encoder), without any change to the method. `h.feature_scores(imp)` picks that layer out of the `{layer: scores}` result. The SAE and its hook are removed when the `with` block ends.

---

## 4. Switch features off

```python
with attach_sae(model, sae, at="transformer.h.6") as h:
    with h.ablate(top):                   # these features' contribution is removed from the activation
        out = model(**inputs)
    # outside the inner block the features are on again
```

Comparing `out` with the normal output shows what the selected features do.

---

## Limitations

- **Loads, does not train**: bring a published SAE (GPT-2 small, Gemma Scope, Llama Scope, ...) or your own weights.
- **One layer per SAE**: the SAE must belong to the model and layer you attach it to; `sae_quality` is the check.
- **SAEs that normalise their input activations are refused**, since their features would not match the raw activations.

## Next Steps

- [Neuron Importance Scoring](neuron-importance.md): `get_neuron_importance` and its options
- [Inside the Model](inside-the-model.md): activation patching and logit lens
- [Multi-Method Comparison](multi-method-comparison.md): compare and combine methods' scores
