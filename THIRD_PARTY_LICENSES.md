# Third-Party Licenses

InterpSuite's own code is distributed under the MIT License (see [LICENSE](https://github.com/Lexsi-Labs/InterpSuite/blob/main/LICENSE)). It bundles no third-party code. Installing InterpSuite pulls in the packages below, each under its own license; the first three have terms that differ from MIT in ways that matter for reuse.

| Package | Installed as | License | Used for |
|---|---|---|---|
| [dl-backtrace](https://github.com/Lexsi-Labs/DLBacktrace) | required, `==0.1.13` | Lexsi Labs Source Available License (LSAL) v1.0 | the DLBacktrace method |
| [zennit](https://github.com/chr5tphr/zennit) | required | LGPL-3.0-or-later (package metadata lists GPLv3+ / LGPLv3+) | LRP on CNNs |
| [lxt](https://github.com/rachtibat/LRP-eXplains-Transformers) | required, `==2.1.0` | BSD 3-Clause | LRP on transformers |
| [torch](https://pytorch.org/), torchvision, torchaudio | required | BSD 3-Clause | models and autograd |
| [transformers](https://github.com/huggingface/transformers), [accelerate](https://github.com/huggingface/accelerate), [datasets](https://github.com/huggingface/datasets) | required | Apache-2.0 | models and data loading |
| [numpy](https://numpy.org/), [scipy](https://scipy.org/) | required | BSD 3-Clause | numerics |
| [matplotlib](https://matplotlib.org/) | required | Matplotlib license (PSF-based) | plots |
| [psutil](https://github.com/giampaolo/psutil) | required | BSD 3-Clause | resource monitoring |
| [pyyaml](https://pyyaml.org/) | required | MIT | CLI configs |

## dl-backtrace

The LSAL is a source-available license, not an open-source one. It allows use, modification, and redistribution for personal, academic, and research purposes; commercial use requires a separate license from Lexsi Labs ([hello@lexsi.ai](mailto:hello@lexsi.ai)). InterpSuite imports `dl-backtrace` only when `DLBacktraceMethod` is used, though the package is installed with InterpSuite by default.

## zennit

Zennit is used as a library and is not modified or bundled. If you redistribute a product that includes it, the LGPL's terms apply to that copy of Zennit.

The license of each installed version is the one in its own distribution; check it with `pip show <package>` before redistributing.
