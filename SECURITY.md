# Security Policy

## Supported versions

| Version | Supported |
|---|---|
| 1.0.x | Yes |
| older | No |

## Reporting a vulnerability

Please do not report security problems in a public issue.

Report them privately, either through GitHub's private vulnerability reporting (the **Security** tab of this
repository, then **Report a vulnerability**) or by email to hello@lexsi.ai. Please include:

- what is affected (module, function, version);
- how to reproduce it, ideally with a minimal example;
- what someone could do with it.

We will confirm that we received your report, work on a fix, and tell you when it is released. Please give us time
to release a fix before you disclose the problem publicly.

## Things to know when using InterpSuite

- **Saved runs are pickles.** `ArtifactManager` loads saved runs with `torch.load(..., weights_only=False)`, which
  can run code stored in the file. Only load artifacts you created or trust.
- **Models and datasets are yours to vet.** InterpSuite loads the models and datasets you point it at, through
  Hugging Face `transformers`, `datasets` and `torchvision`; their own security notes apply.
- **Run manifests record your environment.** A `RunManifest` stores the platform string (operating system and
  version), library versions and the run settings you pass it. It does not store the machine's hostname unless you
  pass one.
- **Pinned PyTorch version.** Default installation pins `torch==2.6.0` because `dl-backtrace==0.1.13` requires it.
  If you need a newer PyTorch release for security patches or Blackwell GPUs, see the override instructions in
  `docs/getting-started/installation.md`.
