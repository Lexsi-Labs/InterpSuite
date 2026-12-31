# InterpSuite CLI Workflow

The `interpsuite` command is documented in the Command Line guide:
[docs/user-guide/command-line.md](../../docs/user-guide/command-line.md). That page lists the config keys the command
reads, the method names it accepts, and its limits (text classifiers only, one input per run).

Two commands, run from the repository root:

```bash
interpsuite list-methods
interpsuite run --config interpsuite/configs/default_config.yaml
```

The first prints the registered method names. The second runs Saliency on a BERT SST-2 classifier and prints
`Saved saliency -> ./interpsuite_artifacts/run-saliency`.

The three YAML files in this folder (`config_multi_method_agreement.yaml`, `config_with_stability_evaluation.yaml`,
`config_calibration_sweep.yaml`) also run with `interpsuite run --config <file>`. The command ignores the keys in them
that the guide does not list.
