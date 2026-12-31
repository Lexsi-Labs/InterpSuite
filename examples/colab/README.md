# Colab notebooks

Each example here exists in two forms:

- `NAME_colab.py` is the Colab "Download .py" export. It is the source: edit this file.
- `NAME_colab.ipynb` is generated from the export by `py_to_ipynb.py`. Do not edit it by hand.

The notebooks carry no outputs and no execution counts.

## What was run

On 30 December 2026 the 15 exports that need no gated model were run as scripts (shell lines such as `!pip` skipped) on an RTX 6000 Ada with the pinned versions and a build of this release, numbered 0.2.1 at the time: the BERT, VGG, GPT-2 and Qwen3-0.6B notebooks, the two method comparisons and `ALL_METHODS_BERT_comparison`. All 15 finish without an error. On the version before, two of them failed (`ALL_METHODS_BERT_comparison` and `DLB_Qwen3-0.6B_textgeneration`); they needed fixes in the notebook and exposed two library faults that 0.2.1 fixes (see the release notes).

Not run: the Llama and Gemma notebooks (gated models) and `IG_Qwen3.5-4B_textgeneration` (needs a newer `transformers` than the pinned one).

## Regenerating the notebooks

After changing a `.py` export, run from this folder:

```bash
python py_to_ipynb.py          # rewrite every .ipynb beside its .py
python py_to_ipynb.py --check  # verify the notebooks match the exports, write nothing
```

The script uses the standard library only. `--check` fails if a notebook is missing or out of date, or if its code cells do not hold every code line of the export in order.

## How an export is split into cells

- The module docstring and every triple-quoted string that stands alone as a top-level statement become markdown cells. The docstring is the title cell and gets a `# ` heading if it has none.
- The code between two of those strings becomes one code cell. Lines starting with `!` or `%` are kept as written.
- Strings that are part of a statement (assignments, function docstrings, call arguments) stay in the code.
- An export with no markdown besides its docstring is split at its comment banners instead (for example the `# CELL 1: ...` blocks). The banner stays at the top of its code cell.
