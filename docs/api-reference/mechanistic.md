# Mechanistic Tools API

Activation patching and the logit lens. These run the model directly (forward passes with hooks); they do not
go through `ExplanationRun`. For a guide with examples, see [Inside the Model](../user-guide/inside-the-model.md).

```python
from interpsuite.mechanistic import activation_patching, logit_difference, target_metric, logit_lens
```

---

## activation_patching

::: interpsuite.mechanistic.patching.activation_patching
    options:
      show_root_heading: false

## PatchingResult

::: interpsuite.mechanistic.patching.PatchingResult
    options:
      show_root_heading: false

## logit_difference

::: interpsuite.mechanistic.patching.logit_difference
    options:
      show_root_heading: false

## target_metric

::: interpsuite.mechanistic.patching.target_metric
    options:
      show_root_heading: false

---

## logit_lens

::: interpsuite.mechanistic.lens.logit_lens
    options:
      show_root_heading: false

## LensResult

::: interpsuite.mechanistic.lens.LensResult
    options:
      show_root_heading: false
