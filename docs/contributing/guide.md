# Contributing

Contributions to InterpSuite are welcome: new methods, evaluation metrics, model support, examples, and documentation.

---

## Development Setup

```bash
git clone https://github.com/Lexsi-Labs/interpsuite.git
cd interpsuite
pip install --extra-index-url https://download.pytorch.org/whl/cu126 -e ".[dev]"
```

The `[dev]` extra installs `pytest`, `pytest-cov`, `black`, `isort`, and `mypy`. This command installs the CUDA build of torch. On a CPU-only machine, which is enough for most of the tests, use the command in [CONTRIBUTING.md](https://github.com/Lexsi-Labs/interpsuite/blob/main/CONTRIBUTING.md#install-in-development-mode).

---

## Running Tests

The test suite lives in `interpsuite/tests/`:

```bash
pytest interpsuite/tests/
```

Tests cover the output contract, targets, evaluation, multi-method comparison, query, scaling, storage, modality, and utilities.

---

## Code Style

```bash
# Format
black interpsuite/
isort interpsuite/

# Type check
mypy interpsuite/
```

Match the surrounding code's conventions: clear names, docstrings on public functions, and comments that explain *why* rather than *what*.

---

## Adding a New Attribution Method

Methods implement the `AttributionMethod` interface and register with `MethodRegistry`:

```python
from interpsuite.core.methods.base import AttributionMethod, MethodRegistry
from interpsuite.core.output import RawOutput

@MethodRegistry.register("MyMethod")
class MyMethod(AttributionMethod):
    def __init__(self, config=None):
        super().__init__(name="MyMethod", config=config)

    def explain(self, model, inputs, target_spec, **kwargs) -> RawOutput:
        # compute attribution; return a RawOutput
        ...
```

Key contract points:

- Return a `RawOutput` with `values`, `method_name`, `target_scalar_value`, and `metadata`.
- Set `target_scalar_value=None` if the method does not optimize a scalar (like DLBacktrace).
- Populate `metadata["layer_wise_neuron_relevance"]` if you want the method to participate in neuron-level analysis, consensus, and importance scoring.
- Declare capability flags (`requires_target_spec`, `requires_gradients`) as needed.

Once registered, the method is usable in `ExplanationRun`, `InterpQuery`, `CalibrationRunner`, and `MethodRecommender` by name.

---

## Adding an Evaluation Metric

Add the metric to the appropriate class in `interpsuite/evaluation/` (`SanityMetrics`, `FaithfulnessMetrics`, or `StabilityMetrics`) and wire it into `run_evaluation` so it is reachable through the config.

---

## Documentation

Documentation is built with MkDocs. To preview your changes:

```bash
pip install -r requirements-docs.txt
mkdocs serve
```

Add new pages to `mkdocs.yml` navigation and follow the existing style: clear language, runnable examples that match the real API, parameter tables, and admonitions for important notes.

---

## Submitting Changes

1. Fork the repository and create a feature branch.
2. Make your change with tests and documentation.
3. Run `pytest`, `black`, `isort`, and `mypy`.
4. Open a pull request describing the change and its motivation.

---

## Reporting Issues

Open an issue at [github.com/Lexsi-Labs/interpsuite/issues](https://github.com/Lexsi-Labs/interpsuite/issues) with the model, task type, method, and a minimal reproduction.
