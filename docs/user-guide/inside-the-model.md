# Inside the Model: Activation Patching and Logit Lens

Attribution methods (LRP, IG, KernelSHAP, ...) score inputs or neurons. The tools in `interpsuite.mechanistic` ask
different questions about the model's internals:

| Tool | Question | Cost |
|---|---|---|
| `activation_patching` | If I copy this layer's activation (at this token) from a clean run into a corrupted run, how much of the clean answer comes back? | one forward pass per layer × token |
| `logit_lens` | What would the model answer if it stopped after layer *i*? | one forward pass |

They are optional and change nothing unless called. Layers are named like the model's modules
(`"transformer.h.6"`, `"model.layers.10.mlp"`); by default every transformer block is used. The blocks are found
automatically for GPT-2, Llama, Qwen, Mistral, Gemma (text models), OPT and GPT-NeoX; for other models (e.g. BERT or
ViT) pass `layers=[...]` with the module names. `logit_lens` needs a model that predicts tokens (a language model
with an unembedding); `activation_patching` works for any model and task, with any metric.

---

## Activation Patching

Two inputs that differ in one detail, here the name-swap (IOI) task:

```python
from interpsuite.mechanistic import activation_patching, logit_difference

clean = tok("When John and Mary went to the store, John gave a drink to", return_tensors="pt")   # -> " Mary"
corrupted = tok("When John and Mary went to the store, Mary gave a drink to", return_tensors="pt")  # -> " John"
metric = logit_difference(tok.encode(" Mary")[0], tok.encode(" John")[0])

res = activation_patching(model, clean, corrupted, metric, tokenizer=tok)
print(res.table())        # one row per block, one column per token
res.top(5)                # the strongest (layer, token) spots
```

Score = (metric after patching − metric on the corrupted input) / (metric on the clean input − metric on the
corrupted input). 1 means that spot alone restores the clean answer; 0 means no effect.

On GPT-2 small the pattern is the one reported by Wang et al. (2022): in the early blocks the deciding information
sits at the repeated name, and in the later blocks it has moved to the last token. The exact scores depend on the
name pairs and prompts used, so this page does not quote them; the two checks that hold exactly for any input are
that patching the last block at the last token gives 1, and patching a whole block at all positions gives 1.

Options:

- `positions="each"` (default; the inputs must have the same number of tokens), `"all"` (all tokens at once; also
  works for images), or a list of token indices.
- `layers=[...]`: any modules, e.g. `[f"transformer.h.{i}.attn" for i in range(12)]`.
- `where="output"` (default) or `"input"` of each module.
- `direction="denoise"` (clean activation into the corrupted run; default) or `"noise"` (the reverse: how much of the
  clean answer is destroyed).
- Batches of prompts: the token the metric reads (the last one, by default) must be a real token in every prompt.
  Use prompts with the same number of tokens, or pad on the left (`tok.padding_side = "left"`); if the metric would
  read padding, `activation_patching` stops with an error instead of returning wrong numbers.
- The model is switched to eval mode while the tools run and put back in its previous train/eval mode afterwards.
- `metric`: any function of the model output that returns one number, or a library `TargetSpec` such as
  `LogProbTarget` or `RefusalMarginTarget`.

## Logit Lens

```python
from interpsuite.mechanistic import logit_lens

res = logit_lens(model, tok("The Eiffel Tower is located in the city of", return_tensors="pt"),
                 tokenizer=tok, target=" Paris")
print(res.table())
res.first_layer_where_top()      # 'transformer.h.10'
```

Each block's output goes through the model's own final norm and unembedding. The table shows each layer's top
guesses, the target's probability and rank, and the KL divergence from the model's real output. `res.final_check` is
the gap between the lens at the last block and the real logits; it should be about 0 (around 1e-4 on GPT-2 in float32). A large value
means the final norm or unembedding was not found; pass `final_norm=` / `unembed=` explicitly. Gemma-2's final logit
soft-capping is applied automatically.

On GPT-2 small, the snippet above shows " Paris" becoming the top guess only in the late blocks
(`transformer.h.10`). The lens can also show a layer ranking the right answer first while the final output is a
different token, i.e. knowledge the last layer does not output. The embeddings "layer" is usually unreadable with
the plain logit lens.

---

## Next Steps

- [Evaluation](evaluation.md): faithfulness metrics for comparing methods
- [Neuron Importance Scoring](neuron-importance.md): score neurons with LRP, Integrated Gradients or DLBacktrace
- [Sparse Autoencoder Features](sae-features.md): load a published SAE and score its features with LRP, Integrated Gradients or DLBacktrace
