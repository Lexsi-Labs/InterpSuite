# Sparse Autoencoder API

Load a pretrained sparse autoencoder (SAELens or Gemma Scope layout), attach it to a model, and check how well it
reconstructs the model's activations. For a guide with examples, see
[Sparse Autoencoder Features](../user-guide/sae-features.md).

```python
from interpsuite.sae import SAE, attach_sae, sae_quality
```

---

## SAE

::: interpsuite.sae.sae.SAE
    options:
      show_root_heading: false

## attach_sae

::: interpsuite.sae.sae.attach_sae
    options:
      show_root_heading: false

## SAEHandle

::: interpsuite.sae.sae.SAEHandle
    options:
      show_root_heading: false

## sae_quality

::: interpsuite.sae.sae.sae_quality
    options:
      show_root_heading: false
