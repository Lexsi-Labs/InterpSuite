# Release Notes

Changes to the library. Each breaking change says how to get the old behaviour back, where that is possible.

## 1.0.0 (30 December 2026)

The first public release. It was numbered 0.2.1 while it was being prepared. Result files that name a 0.2.1 build
or wheel were run on this code as it stood before the LRP-on-CNN entry below was added.

### Breaking changes

These four change the scores or the saved record of a run. Each says how to get the old behaviour back, where that
is possible.

- **DLBacktrace output.** A single generated token now gives one score per input token as the canonical
  output (it used to be the whole relevance trace, which stays in `raw.values["relevance_trace"]`). On
  DistilBERT and BERT classifiers every token score was zero, because `dl-backtrace` stops at the node that adds
  the embeddings; the scores are now read from that node, with a warning and
  `raw.metadata["token_relevance_source"]`.
- **DLBacktrace generation ran causal language models without the causal mask on a GPU.** With the attention
  mask on a CUDA device and the default fused (`sdpa`) attention, transformers passes the causal mask through
  `AttentionMaskConverter._unmask_unattended`, and `dl-backtrace` 0.1.13 executes the
  `torch.all(dim=-1, keepdim=True)` inside it without its arguments. That multiplied the whole mask by zero, so
  its forward pass was not the model's and the relevance explained another computation, with no error. With the
  pinned versions its logits were off by up to 69 on GPT-2, 26 on Qwen3-0.6B and 6.8 on Llama-3.2-1B. A CPU
  device, eager attention and one-token prompts were not affected. DLBacktrace scores
  for decoder-only models computed before this fix with default attention on a GPU, the example notebooks
  included, need a re-run. Now:

    - For inputs without padding, `DLBacktraceMethod` replaces that step (the identity there) while
      `dl-backtrace` traces and runs the model. Its logits then equal the model's on GPT-2, Qwen3-0.6B and
      Llama-3.2-1B (12 of 12 prompts each, largest difference 0.0000).
    - Every greedy generation run compares DLBacktrace's first-step logits with one forward pass of the model,
      records `raw.metadata["first_token_check"]`, `["attention_implementation"]` and
      `["causal_mask_step_replaced"]`, repeats the run with eager attention if they differ, and raises a
      `RuntimeError` if they still do (a padded prompt is the known case). `config={"allow_mismatch": True}`
      returns the scores with a `RuntimeWarning` instead.
    - A padded input is run with eager attention first (the mis-executed step is skipped there). If the run
      cannot be checked against the model (several prompts, sampling or beams), a padded input is refused
      with a `ValueError`. The comparison ignores the tokens a repetition penalty changes.
    - `config={"attention_implementation": "loaded", "allow_mismatch": True}` gives the old behaviour.
  **Results change** for DLBacktrace generation on models loaded the default way on a GPU, and by the code path
  also for `ImportanceScorer` with DLBacktrace (that was read from the code, not run).
- **The input hash of a saved run is a hash of the input.** `ArtifactManager.save_run` filled
  `manifest.input_hash` from the attribution scores, so two methods on one input got different hashes.
  `ExplanationRun` now records a hash of the model inputs in `raw.metadata["input_hash"]` and `save_run` uses it;
  a run without one keeps an empty hash unless the caller sets it. Hashes in manifests saved earlier do not
  identify the input.
- **Integrated Gradients: `baseline="auto"` starts generation from the EOS token.** The order for generation is
  now EOS, PAD, BOS (it was PAD, EOS, BOS); every task other than generation keeps PAD first. On the three Llama models measured
  through the library, EOS left a smaller completeness gap than
  PAD at 64 and 256 steps. This changes IG scores on generation models whose config defines both tokens;
  `baseline="pad"` restores the old start. Results in this repository computed before the change, including the
  IG rows of the token-deletion check, used the old order.

### Other changes

#### API, scoring, and code-review fixes

- **`ig_baseline` in the importance scorers.** `get_neuron_importance`, `ImportanceScorer` and
  `IGImportanceScorer` take `ig_baseline` (`"auto"` by default, or `"pad"`, `"eos"`, `"bos"`, `"zero"` or a token
  id) and pass it to Integrated Gradients. Before, they always used `"auto"`, so scores made from another start,
  such as the zero start of earlier development versions, could not be reproduced through them.
- **Fixes from a review of the paper against the code.** The CLI used to fall back to the predicted class when
  `task.target_spec` could not be resolved; it now stops with an error, and it prints a line when no target is
  given. CLI-saved manifests now record the seed and the target. `peak_cpu_ram_gb` was the starting value because
  the monitor switched itself off before its last reading; it is now the larger of the start and end readings.
  An evaluation metric that was requested is marked failed when the scores cannot be read (it used to be left
  out). Sequential runs of a method that uses no scalar target (attention) no longer record
  `target_semantics_applied=True`. DLBacktrace warns when it is given a target it cannot use.
  `visualize_dlbacktrace()` says when the Graphviz program `dot` is missing, instead of failing inside the
  graphviz package.
  The built-in calibration datasets (`dataset="wikitext-2"`, `"sst2"`) are loaded by their full Hub ids
  (`Salesforce/wikitext`, `stanfordnlp/sst2`); huggingface_hub 1.0 and newer reject the old short names.
- **Fixes from a second code review.** After an LRP run with a canonizer the model is now put back also when the
  canonizer fails half-way, and the layer hooks are removed when the attribution raises. ZBox bounds given per
  channel (shape `[1, C]`) no longer stop the range check. The DLBacktrace first-token check now counts a huge
  positive score as a difference; only switched-off tokens are left out. A manifest whose method config holds an
  object such as a canonizer is written with the object's class name instead of failing; a metric or target
  that JSON cannot write still raises. The restore after a canonized run puts back only what Zennit's canonizers
  set, so state a module keeps for itself during the forward pass is left alone. A failed stability check now
  makes the overall status FAIL.
- **Plain text in reports and examples.** The evaluation report, the status lines the library prints and the
  example scripts no longer use emoji or tick marks. The wording of the messages is otherwise the same.
- **LRP on CNNs: two warnings and a `canonizers` option.** The default map on a torchvision ResNet18 put 20% of
  its weight on 50 pixels. InterpSuite passes Zennit's result through unchanged; the cause is two settings.
  The ZBox rule of the first layer was given the range 0 to 1 for an ImageNet-normalised input, and no
  canonizer was used, so relevance doubled at each skip connection (it summed to 252 on ResNet18 and to about
  63,600 on ResNet50, where a run that conserves relevance sums to at most 1). `LRPMethod(config={"canonizers": [...]})` now passes Zennit
  canonizers through, and the model's parameters are put back after the run (Zennit 1.0.0 leaves merged
  weights in `state_dict()`). A `RuntimeWarning` is given when the input lies outside the ZBox range, and
  another when the model has BatchNorm layers and no canonizer. The defaults are unchanged, so existing
  scores do not move. The image on the home page now uses the input range. On MobileNetV2 and EfficientNet-B0
  the relevance is inflated too and Zennit has no canonizer for them.
- **Saliency and Gradient×Input work on a frozen model and inside `torch.no_grad()`.** They need the gradient
  with respect to the embeddings, not the parameters, so the embedding output is made the start of the graph.
- **Saliency with `GenerationConfig`** raised "Unexpected attribution tensor shape". The multi-token loop now
  reduces Saliency's per-token gradient vector to one score per token; the matrix equals
  `GenerationAttributor(method="saliency")`.
- **Qwen3: neuron scores of `q_norm` and `k_norm`.** These layers sit inside attention and emit
  `[batch, tokens, heads, head_dim]`. The reduction to one score per neuron read that as an image map and kept
  the token axis, so `CalibrationRunner` stopped with "size of tensor a (5) must match the size of tensor b (8)"
  on prompts of different lengths, and `InterpQuery` returned one value per token for those layers. LayerNorm
  and RMSNorm outputs now keep their last axis. `CalibrationRunner` names the layer if shapes still differ.

#### DLBacktrace fixes and diagnostics

- **DLBacktrace errors say what is wrong.** `dl-backtrace` can fail to import for reasons other than a missing
  package: no `setuptools`, or no CUDA toolkit for the kernel it compiles at import. The library used to report
  "DLBacktrace library is required. Please install it." in the first case and let a raw `OSError` through in the
  second. It now raises one `ImportError` that names the cause, and `interpsuite.dlbacktrace_status()` returns
  it without running anything. `setuptools` is now a dependency.
- **A DLBacktrace run no longer freezes the model.** `dl-backtrace` calls `model.requires_grad_(False)` on the
  model it is given and sets the default dtype, cuDNN and TF32 flags, deterministic algorithms and the gradient
  mode for the whole process, and puts none of it back. After a DLBacktrace run, `GenerationAttributor` with
  Saliency or Gradient×Input failed with "element 0 of tensors does not require grad", and a training loop on
  that model would have updated nothing. Each parameter's `requires_grad` and those settings are now restored
  after the run.
- **Errors that name the cause.** A DLBacktrace run on a model that is not float32 raises a `ValueError` that
  says so and how to cast it (it used to fail inside the tracing). A model `dl-backtrace` cannot export (Gemma 3)
  and a run that exhausts GPU memory raise a `RuntimeError` that says which and what to use instead; when every
  attempt fails, all their errors are reported. `ImportanceScorer` reports the first sample error when samples
  fail. LRP with `transformers` 5 says that LXT is installed but cannot be imported with that version, where it
  used to say "install lxt". A `dl-backtrace` import failure the library does not recognise now also says when
  torch sees no CUDA device.
- **DLBacktrace with `min_new_tokens`.** The first-token check reported a mismatch of 1e9 on a correct run when
  `min_new_tokens` was set, because `dl-backtrace` switches the end-of-sequence token off with -1e9 (`dlb_auto_sampler.py`) and the check
  compared that with the model's logit. Tokens a logits processor switched off are now left out of the comparison.
- **Saving a DLBacktrace run.** `ArtifactManager.save_run` failed with a `PicklingError` on a DLBacktrace text run,
  because the output's metadata holds the live DLBacktrace context. The saved output now leaves that context out
  (a loaded run cannot call `print_all_relevance_info` or `visualize_dlbacktrace`; the scores and traces are
  saved as before).
- **dl-backtrace no longer silences warnings.** It calls `warnings.filterwarnings("ignore")` when it is imported
  and switches categories off while it runs, which hid every later warning in the process. The caller's filters
  are restored after the import and after each run.
- **DLBacktrace on a one-token prompt** raised "Cannot create Dim with inconsistent min=1, max=1". Fixed.
- **DLBacktrace finds `ninja` in the environment.** With Python started by its full path and the environment not
  activated (a Jupyter kernel, a service), the import stopped with "Ninja is required to load C++ extensions"
  although `ninja` was installed. The environment's scripts directory is now put on `PATH` before the import,
  and the error names `ninja` when it is really missing.

#### GPU, dependency, and 2026-model compatibility

- **`numpy<2.6`.** A fresh install on Python 3.12 resolved `numpy` 2.6.0, with which `import tensorflow` (2.22.1,
  installed by `dl-backtrace`) fails. `transformers` imports TensorFlow when it is present, so no model class
  could be loaded. `numpy` 2.5.5 works.
- **GPUs newer than torch 2.6.0** (RTX 50 series, RTX PRO 6000 Blackwell) are now named as unsupported in the
  installation page, and DLBacktrace says so when its kernel build stops with `Unknown CUDA arch`.
- **A clear error on those GPUs.** torch 2.6.0 only warns on a card it was not built for, and a run then stalled
  with the GPU idle. `ExplanationRun.execute()` and `GenerationAttributor.explain()` now raise a `RuntimeError`
  before the first forward pass. It names the card and the torch build and says to use the CPU or an older GPU.
  `interpsuite.unsupported_gpu_reason(device)` returns the same text, or `None`. Checked on an RTX PRO 6000
  Blackwell: the error comes at once, and the same model then runs on the CPU. Every entry point that goes
  through `ExplanationRun` is covered; calling a method's `explain()` directly is not.
- **A torch build that runs on those GPUs.** The error and the installation page give one: torch 2.7.1+cu128,
  installed over the pinned 2.6.0. On an RTX PRO 6000 Blackwell, with `dl-backtrace` 0.1.13 and `transformers`
  4.52.3, the test suite passed (364 passed, 1 skipped) and all eight methods returned scores on GPT-2 and
  DistilBERT, and DLBacktrace builds and runs. The pin itself is unchanged, because
  `dl-backtrace` requires exactly `torch==2.6.0`.
- **`logit_lens`, `activation_patching` and `sae_quality`** raise the same unsupported-GPU error.
- **`datasets>=3.0`.** A fresh install resolved `datasets` 2.14, which cannot be imported with current `pyarrow`
  (`PyExtensionType` was removed), so the built-in calibration datasets could not be loaded.
- **Task-by-method matrix**: every task type with every
  method on the pinned install, one row each, 148 rows: three SST-2 classifiers, GPT-2, Qwen3-1.7B, Llama-3.2-3B,
  Llama-3.1-8B, Qwen3-8B, Gemma-3-4B, Phi-4-mini, Mistral-7B and five torchvision image models. Everything runs
  with the right output except: DLBacktrace on a left-padded prompt (a warning in that run, an error now), on Gemma 3 and Phi-4-mini (cannot be
  exported; clear error), and on 4B and larger models (not run: float32 and three times the weights in memory).
  Models released in 2026 (Gemma 4, LFM2.5, Qwen3.5) cannot be loaded with the pinned `transformers` 4.52.3. What runs on them
  with the newest versions installed over the pins differs by model.
- **Token deletion check**: six methods on three SST-2
  classifiers and on GPT-2, Llama-3.2-1B, Qwen3-0.6B and Gemma-3-1B, with the pinned versions. With its forward
  pass fixed, DLBacktrace's top tokens matter far more than random ones on Llama-3.2-1B (+6.55 ± 0.71; +0.87 ±
  0.56 before), on Qwen3-0.6B (+11.90 ± 1.05) and on GPT-2 (+3.29 ± 0.97). `dl-backtrace` cannot export
  Gemma-3-1B. Its recovered classifier scores are clearly above random only on BERT. LRP on GPT-2 has to be
  ranked by magnitude, because the target logit is negative. The DLBacktrace and LRP pages say so.
- **Models released in 2026.** Qwen3.5, LFM2.5 and Gemma 4 need `transformers` 5. They run in a separate
  environment with InterpSuite installed by `pip install --no-deps` (see the installation page). Neither `lxt` 2.1
  nor `dl-backtrace` 0.1.13 can be imported with `transformers` 5, so LRP and DLBacktrace are unavailable there.
  What runs on each family is in [Supported Models](supported-models.md).

#### Docs and examples

- **Docs site and logo.** The site uses the Material theme and the design of the other Lexsi Labs library sites
  (SafeTune, CircuitKIT), with the new InterpSuite logo; the home page is shorter. The README and the home page
  name the licences of the libraries InterpSuite installs (DLBacktrace, Zennit, LXT).
- **Docs: the Applications page is removed**, with the README's Applications table and the home page's link cards.
- **Docs and examples.** The home page and README show a token map and a pixel map drawn from library runs
  (`docs/assets/make_figures.py`). The example scripts are grouped into `quickstart/`, `evaluation/`, `analysis/`,
  `pruning/`, `scale/` and `cli/` under `examples/`; file names are unchanged. `examples/colab/` gains `.ipynb`
  notebooks generated from the `.py` exports, without outputs. The 15 exports that need no gated model run
  without an error on a GPU with this version; two needed fixes first (`ALL_METHODS_BERT_comparison`,
  `DLB_Qwen3-0.6B_textgeneration`).

## 0.2.0 (28 December 2026)

### Breaking changes

These change the numbers that existing code produces.

**Integrated Gradients: default baseline.** IG used to start from the embedding of token id 0 (a zero vector
for Gemma and other scaled embeddings). In GPT-2, Llama-3 and Qwen, token id 0 is `"!"`, so the baseline was
a real token. The default is now `baseline="auto"`: the PAD token's embedding when the model config has a
valid `pad_token_id`, otherwise the EOS token's, otherwise the BOS token's (the usual stand-in for a missing PAD
token), otherwise a zero vector with a `RuntimeWarning` (Gemma / scaled embeddings: always a zero vector). The baseline
used is recorded in `raw.metadata["baseline"]`. BERT-family models have PAD = id 0, so their baseline does not
change.
Old behaviour: `IntegratedGradients(config={"baseline": 0})`.
Recommended for decoder language models whose config defines an EOS token: `baseline="eos"` with
`n_steps=256`. It added up best in the five-model check below; `auto` keeps its order (see
[Which start to use](methods/integrated-gradients.md#which-start-to-use)).
Development builds of this release before the EOS / BOS fallback started from a zero vector on every model
without a PAD token (Llama-3, Qwen3, Gemma), and the IG numbers in our earlier results and the preprint were
made that way: `IntegratedGradients(config={"baseline": "zero"})` reproduces them. On models with scaled
embeddings (Gemma) only `"auto"` and `"zero"` are accepted; a token baseline (`"pad"`, `"eos"`, `"bos"` or an
id) now raises a `ValueError` instead of silently starting from zero.

**Integrated Gradients: frozen target.** For `MaxLogitTarget`, and `LogProbTarget` without a `token_id`, IG
now fixes the target token (or class) to the model's prediction on the real input and scores every
interpolation step on that same token. It used to re-pick the argmax at every step, so the steps could score
different tokens and the attributions did not add up to the output change. `RefusalMarginTarget`,
`LogitTarget` and other targets are not affected. The frozen token is recorded in
`raw.metadata["frozen_token_id"]` (or `frozen_class_idx`).
Old behaviour: `IntegratedGradients(config={"freeze_target": False})`.

**Integrated Gradients: float32 sums.** IG used to add up its per-step gradients in the model's own
dtype. In bfloat16 that running sum keeps only about 3 significant digits, so once it is a few hundred
times larger than one step most of each new step is rounded away. IG now sums in float32 whatever the
model dtype, and returns float32 attributions. Scores on float32 models do not change. Scores on
bfloat16 / float16 models do (less is lost to rounding). There is no switch back. This does not make IG add
up on Llama, Qwen or Gemma with a zero-vector start; see Known limitations.

**Comprehensiveness and sufficiency (evaluation).** `deletion_curve()` and `insertion_curve()` now also
return `comprehensiveness_topk` and `sufficiency_topk`: the ERASER definitions (DeYoung et al., 2020),
averaged over the top 1 / 5 / 10 / 20 / 50% of features. `comprehensiveness_topk` is "confidence drop
after removing only the top features" (higher is better). `sufficiency_topk` is "confidence lost when
keeping only the top features" (**lower** is better). The per-k values are in `*_topk_bins`.
The old keys `comprehensiveness` and `sufficiency` keep their old meaning (drop after deleting 100% of the
features; confidence with 100% inserted). Both are the same for every attribution method, so they cannot
compare methods. Use the `*_topk` keys for that.
The evaluation config (`faithfulness` block of the YAML / `evaluation_config`) accepts two new keys:
`ranking` (`"abs"`, the default and old behaviour, or `"signed"`) and `topk_bins` (a list of fractions).
`display_evaluation_results` now reports the top-k values, and its findings use them as well as the AUCs.
With `ranking="signed"` the curves rank the signed view of the scores (`canonical.view("signed")`). Before,
they ranked `canonical.values`, which for IG and Gradient x Input on images is a magnitude, so "signed" ranked
those by magnitude. Each curve now records which view it ranked in `ranking_view`. Saliency has no signed view
(both rankings are the same for it).

**LRP (LXT backend): the patch is removed after each call.** LXT works by patching `torch` /
`transformers` code. That patch used to stay installed for the rest of the Python process. Every gradient
method run after the first LRP call (IG, Saliency, Gradient x Input), on any model, then ran with LRP's
rules. The patch is now removed after each LRP call, so results of methods run after LRP change (they are
now what their names say). LRP's own results do not change.
Old behaviour: `LRPMethod(config={"keep_patched": True})`.
Limits of this fix:

- Removing the patch restores the original module attributes and re-assigns `__class__` on the model's
  submodules, and the patch is applied again on every call. This is **not thread-safe**: do not run LRP
  and another method on models from the same `transformers` family in parallel threads of one process.
  Separate processes are fine.
- It fixes a leak between methods. It does not change how close LXT's LRP is to conservation (see
  "Known limitations" below).

**LRP: partial rules are labelled.** For RoBERTa, DistilBERT, DeBERTa, ELECTRA, ALBERT and Hugging Face
ViT / DeiT / Swin, LXT applies only its LayerNorm rule (no attention or activation rules). These runs are now
labelled `backend="lxt_partial"` (with a `RuntimeWarning`) instead of `"lxt"`. Qwen-MoE / Qwen3.5 have no LXT
rules and are labelled `generic_input_x_grad`. Numbers do not change; only the label.
Rules are now only claimed for the classes a model is built from:

- OPT, GPT-Neo and GPT-NeoX got only the LayerNorm rule but were labelled `"lxt"`; now `"lxt_partial"`.
  Numbers do not change.
- Gemma 1 / 2 were routed to Gemma 3's classes, which they do not use, so they got no rules while labelled
  `"lxt"`. They are now labelled `generic_input_x_grad`. Numbers do not change.
- Phi-1 / Phi-2 were routed to Phi-3's classes, which they do not use (plain Gradient x Input, labelled
  `"lxt"`). They now get the LayerNorm rule, labelled `"lxt_partial"`. Numbers change.
- Falcon got LLaMA's gated-MLP rule, which does not fit its MLP. It now gets the LayerNorm rule, labelled
  `"lxt_partial"`.
- Mixtral was routed to Mistral's classes, which it does not use. It now gets LLaMA's RMSNorm and attention
  rules on its own classes (no rule for the mixture-of-experts layers), labelled `"lxt_partial"` with
  `lrp_rules="RMSNorm and attention only"`. Numbers change.

**LRP on BERT: the attention and activation rules now apply.** LXT patches BERT by copying its own
versions of BERT's classes into `transformers`. A model loaded before the patch keeps the old classes, so
BERT only got the LayerNorm rule, while the result was labelled `"lxt"` (a BERT loaded after an earlier
LRP call in the same process did get LXT's classes, because that patch was never removed). InterpSuite now points the loaded
model's layers at LXT's classes for the length of the call, so BERT LRP scores change. They now match LXT's
documented usage (patch first, then load the model).
LXT 2.1's copy of BERT's attention comes from `transformers` 4.53 or older. From 4.54 on, `transformers`
passes it arguments it does not accept (`cache_position`, then `past_key_values` in 4.56), and every forward
pass used to crash. There none of LXT's BERT classes is used: only the LayerNorm rule applies (as before
this release, and as for RoBERTa / DistilBERT), a `RuntimeWarning` is raised, and the result is labelled
`backend="lxt_partial"`, `lrp_rules="LayerNorm only (...)"`. On a 12-layer BERT fine-tuned on SST-2
(5 sentences), the relevances summed to -0.15 to +1.6 times the logit with all of LXT's rules
(transformers 4.53.3), and to -10 to +14 times with the LayerNorm rule alone (4.57.6). LXT's activation
rules are not used on their own: without the attention rule they gave -21 to +5 times. None of these adds
up to the logit; the full rules come closest. For BERT LRP, use `transformers<=4.53`. BERT LRP scores
therefore depend on the installed `transformers` version: scores from 4.53 or older and from 4.54 or newer
are not comparable.

**LRP generic fallback on images.** The generic Input x Gradient fallback summed the last axis of image
inputs (the image width), returning `[batch, C, H]`. It now returns `[batch, C, H, W]` and the projector
sums the channels.

**AttentionWeights.** For a single prediction it now raises a `ValueError` when the model returns no
attention weights (load the model with `attn_implementation="eager"`). It used to return uniform scores
without saying so. Inside the generation loop (`GenerationAttributor(method="attention")`) it still falls
back to uniform scores, but now with a `RuntimeWarning` and `metadata["attention_fallback"] = "uniform"`
(`None` when real attention weights were used). On encoder classifiers
(BERT, DistilBERT, RoBERTa, ...) it now reads the attention from the `[CLS]` token, which their
classification head uses, instead of the last token.
Old behaviour for the query position: `config={"query_position": "last"}`.

**ValueZeroing.** It used to score `logits[0, -1, class_idx]` with `class_idx` taken from the target
(0 when the target has none, e.g. `MaxLogitTarget`), so it often scored token id 0. It now uses the target
specification, frozen like IG's, and also runs on classifiers. Note that it zeroes each token's input
embedding (token occlusion, as in Li et al., 2016), not value vectors.

**Neuron scores for Hugging Face `Conv1D` (GPT-2).** `get_neuron_scores()` now returns one score per output
neuron for `Conv1D` layers. They were treated like convolutions and returned per-token values.

**`pruning_integration`: inconsistent neuron scores now raise.** When a layer's neuron-score size changes
between calibration samples (the scores are per-token, not per-neuron), the layer used to be skipped without
a message. It now raises `RuntimeError`. Variable-length inputs through a layer type whose
`get_neuron_scores()` still returns per-token values will stop with this error. The `Conv1D` case above is
fixed; for any other layer type that hits it, please open an issue.

**GenerationAttributor with `method="saliency"`.** Saliency returns one gradient vector per token
(`[1, T, D]`). The generation loop flattened it and kept the first T numbers, so each "token score" was one
embedding dimension of the first token. It now sums |gradient| over the embedding for each token, the same
reduction as the canonical projection. Saliency matrices from `GenerationAttributor` change completely
(example 12 and the GPT-2 Colab use it). Integrated Gradients and Gradient x Input already returned one score
per token and do not change.

**KernelSHAP: sampling seed.** When not every coalition fits the sample budget, KernelSHAP samples
coalitions. It always used seed 0 unless `config["seed"]` was set, so the run seed never reached it and a
seed-stability check always reported 1.0. It now uses the run's seed (`ExplanationRun(seed=...)`, read with
`torch.initial_seed()`) when `config["seed"]` is not given; the seed used is in `metadata["sampling_seed"]`.
Exact runs (every coalition evaluated) do not change.
Old behaviour: `KernelSHAP(config={"seed": 0})`.

**SAE loading.**

- Gemma Scope SAEs (`params.npz` with no `cfg.json`) were loaded with the decoder bias subtracted from the
  input before encoding, which Gemma Scope does not do, so every feature activation was off. They now encode
  `x @ W_enc + b_enc`. SAELens SAEs follow their `apply_b_dec_to_input` as before. Pass `subtract_b_dec=` to
  override.
- An SAE whose `architecture` is not `standard` or `jumprelu` (e.g. `topk`, `gated`) used to load as a ReLU SAE.
  It now raises `NotImplementedError`.
- `sae_quality()["variance_explained"]` used each batch's own mean for the total variance, so the number
  changed with the batch size. It now uses one mean over all positions of all batches.
- `attach_sae` registered its hook before adding the SAE module and outside its `try`, so a failure there (e.g.
  a `name` with a dot) left the hook on the model. Both steps are now undone on any failure.

**Activation patching: positions.** An explicit list of positions was not checked: clean and corrupted inputs of
different lengths or with different padding were patched slot by slot, and an out-of-range position wrapped
around (`p % n_tokens`). Per-token patching (`positions="each"` or a list) now requires the same shape and the
same attention mask in both runs, and a position outside `-n_tokens .. n_tokens - 1` raises `ValueError`.

**Run manifests no longer store the hostname.** `RunManifest.hostname` is now empty by default, since a
machine's name can identify a person or an organisation. Pass `hostname=socket.gethostname()` to record it.

**Saliency, Gradient x Input and IG on torchvision models.** These methods called `model(pixel_values=x)`,
which torchvision models and `nn.Sequential` (`forward(x)`) reject with a `TypeError`, so the install page's own
"Verify Installation" example failed. A model whose `forward` does not name `pixel_values` (and takes no
`**kwargs`) now gets the image positionally, as the LRP backend already did; Hugging Face vision models are called
as before. Layer-wise runs also no longer print PyTorch's warning about reading `.grad` on a non-leaf tensor.

**Python 3.10 or newer.** `requires-python` is now `>=3.10`, which is what CI tests (3.10 and 3.11).
Python 3.9 reached its end of life in October 2025.

### Added

- `KernelSHAP`: perturbation method (forward passes only). Scores add up to f(all) - f(none); exact
  when every subset fits the sample budget. Images use 16x16 patches by default.
- Canonical views: `canonical.view("signed")` and `canonical.view("magnitude")`, with
  `provenance["default_view"]`. The default `values` are unchanged.
- `consensus(strategy="veto" | "strict")` and `rank_scope="global"`. The default `rank_scope="layer"` is
  unchanged.
- `interpsuite.sae`: load SAELens / Gemma Scope sparse autoencoders, attach them to a model, score their
  features, and check their quality (`sae_quality`).
- `interpsuite.configure_logging(level)`: show the library's log messages (e.g. `"INFO"`, `"DEBUG"`).
  `DLBacktraceMethod(config={"debug": True})` uses it; it used to stop with an `ImportError`.
- `interpsuite.mechanistic`: `activation_patching`, `logit_difference`, `target_metric`, `logit_lens`.
  `target_metric` refuses targets that pick the top token themselves (`MaxLogitTarget`, `LogProbTarget`
  without `token_id`, `GenerationTarget`): the clean, corrupted and patched runs would each be scored on
  their own top token. Name the token instead.

- Documentation: pages for Attention Weights and Value Zeroing (with `GenerationAttributor`) and for the
  `interpsuite` command line; the supported-models page lists every LRP route and its label; every exported
  name is documented; `CITATION.cff`, `AUTHORS.md`, `CODE_OF_CONDUCT.md` and `SECURITY.md`.

### Known limitations

- **LRP conservation.** LXT's LRP is not exactly conservative on models with bias terms and normalization
  layers: the input relevances do not have to sum to the target logit. Every LRP call now records
  `raw.metadata["relevance_sum"]` and the relative gap `raw.metadata["conservation_gap"]`
  ((sum - output) / |output|); the LXT backend also keeps the absolute `conservation_error`. Check the
  gap before reading LRP scores as a decomposition of the logit: on Llama-3.2-1B the relevances summed to
  23-34% of the logit (6 prompts, bfloat16 and float32). The library's tests bound the gap only on tiny
  random models without bias terms (Llama, Qwen3); for models with biases (GPT-2, BERT) they only check
  that a finite gap is reported.
- **IG in `bfloat16`.** IG is the method most sensitive to `bfloat16`. Across nine models (six from 2026: Qwen3.5-0.8B/2B/4B/9B, LFM2.5-1.2B, Gemma-4-12B; plus OLMo-3-7B, Qwen3-8B, Llama-3.1-8B; 100 prompts each), Saliency, KernelSHAP, and LRP (on the three earlier models, where it runs) kept rank correlation ≥ 0.94 between `float32` and `bfloat16` (Gradient×Input matched them except on Gemma-4-12B at ρ = 0.72), whereas IG fell to ρ ≤ 0.80 on Gemma-4-12B, Qwen3-8B, Qwen3.5-2B, and Qwen3.5-4B with the top token changing on 34–58% of prompts. Faithfulness metrics shifted by at most 0.038 and missed it. Run IG in `float32` when its scores will be used.
  An earlier check for 0.2.0, on 13 models (124M to 8B, 100 prompts each), found the same pattern: Saliency,
  Gradient x Input, LRP and KernelSHAP kept a rank correlation of at least 0.97, IG fell to 0.50-0.72 on SmolLM3-3B,
  Qwen2.5-7B and OLMo-2-7B with its top token changing on 20-39% of prompts, and the faithfulness metrics changed by
  at most 0.024.
- **BERT LRP needs `transformers<=4.53`.** `pyproject.toml` allows newer versions, which the rest of the
  library supports. With 4.54 or newer, BERT LRP uses only the LayerNorm rule, raises a `RuntimeWarning`
  and is labelled `backend="lxt_partial"` (see "LRP on BERT" above). For BERT LRP, install the `bert-lrp`
  extra, which pins `transformers>=4.52.3,<4.54` (`pip install -e ".[bert-lrp]"` from a clone, or
  `"interpsuite[bert-lrp] @ git+https://github.com/Lexsi-Labs/interpsuite.git@main"`).
- **IG from a zero vector on Llama, Qwen and Gemma.** Before the EOS and BOS fallback, a model with no PAD
  token (Llama-3, Qwen3, Gemma) made `baseline="auto"` start IG from a zero vector; `auto` now tries the EOS
  and then the BOS token first. Through the library on five models (12 prompts, float32 except Gemma-3-12B in bfloat16), the model's own PAD token was not much better than the zero vector: 26 to 110% at 64 and 256 steps on the three Llama copies that define one. The EOS token gave a smaller gap than PAD at 64 and 256 steps on all three, and at 256 steps it added up on Llama-3.2-3B and Llama-3.1-8B (median 0.4% and 0.8%), but not on Llama-3.2-1B (10%) or Qwen3-8B (43 to 90%; it has no PAD token, so `auto` already starts it from EOS). BOS was erratic. No start that `auto` picks met the pre-set rule (a median gap of 5% or less at 64 steps). Since 1.0.0 `auto` tries EOS before PAD for generation; check the sum either way. The figures below are from the
  zero start. From that start, IG's scores do not add up to
  f(input) - f(baseline): on five models from 1B to 12B (bfloat16) the median gap is 28 to 95% at 16, 64
  and 256 steps. On Llama-3.2-1B and Llama-3.1-8B in float32 the gap is as large, and the library's sum
  equals a separate reference sum, so neither rounding nor the summing causes it. More steps do not help,
  because the problem is the starting point. On those two models (float32) the logit is exactly 0 at the
  zero vector but already 2 to 12 at alpha = 1e-12 (median 4.9 and 6.6). At that size each layer is close
  to linear, because RMSNorm's eps (1e-5) is far larger than the mean square of its input, but the gain is
  large: the norm multiplies its input by about 1/sqrt(eps) (about 300, times its weight) instead of
  bringing it to a fixed size. The hidden-state sizes at alpha = 1e-12 show the residual stream growing 2
  to 580 times per layer until it reaches normal size, after layer 8 on Llama-3.2-1B (all 12 prompts) and
  after layer 9 on Llama-3.1-8B (all 6 prompts); from there on it is about as large as for the real input.
  So the logit has already moved before the first point of any step grid. With 1,024 points in each decade
  from 1e-12 to 1, IG matches the logit change over that range (median gap 0.8% on Llama-3.1-8B, 9% on
  Llama-3.2-1B). Do not read zero-start IG scores on these models as a split of the
  logit; how well they rank tokens has not been tested. A token baseline avoids the zero vector but does not
  make IG add up by itself: see the Llama-3.2-1B numbers at the start of this item.
  On models released in 2026 (InterpSuite 1.0.0, `transformers` 5.27.1, 12 prompts, float32), the EOS start that `auto`
  picks added up at 256 steps on LFM2.5-1.2B (median 0.2%) and Qwen3.5-9B (3.2%) but not on Qwen3.5-2B (21%); from
  the zero vector the gap on these three was 40 to 552%. Gemma-4-12B allows only the zero start (scaled embeddings),
  with a gap of 94 to 115%.
