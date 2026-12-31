# Contributing to InterpSuite

Thank you for your interest in contributing to InterpSuite! We welcome contributions from everyone.

## Code of Conduct

Please note that this project is released with a [Contributor Code of Conduct](CODE_OF_CONDUCT.md). By participating in this project you agree to abide by its terms.

## How Can I Contribute?

### Reporting Bugs

- Use the GitHub issue tracker to report bugs
- Include a clear, descriptive title and description
- Provide a reproducible minimal example
- Include your Python version, PyTorch version, and OS
- Attach relevant error messages or logs

### Suggesting Enhancements

- Open an issue with the `[enhancement]` prefix
- Describe the enhancement clearly and explain why it would be useful
- Provide code examples if applicable
- Link to related discussions or papers

### Pull Requests

1. **Fork and branch**: Create a feature branch from `main`
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Install development dependencies**: see [Install in development mode](#install-in-development-mode) below

3. **Write code** following the style guide below

4. **Write tests** for your changes:
   ```bash
   pytest interpsuite/tests/ -v
   ```

5. **Run linting and type checking**:
   ```bash
   black interpsuite/
   isort interpsuite/
   mypy interpsuite/
   ```

6. **Update documentation** if needed

7. **Commit and push**:
   ```bash
   git commit -m "Brief description of changes"
   git push origin feature/your-feature-name
   ```

8. **Create a Pull Request** with a clear description of the changes

## Development Setup

### Clone the repository

```bash
git clone https://github.com/Lexsi-Labs/interpsuite.git
cd interpsuite
```

### Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Install in development mode

```bash
# CPU-only torch is enough for the unit suite.
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"          # add ,gpu for GPUtil-based VRAM tracking
```

On a CUDA machine use the command in the [docs contributing guide](docs/contributing/guide.md#development-setup)
instead.

Valid extras are `dev`, `gpu`, `bert-lrp`, and `all` (= `dev` + `gpu`). The heavy
attribution backends (`transformers`, `lxt`, `dl-backtrace`, `zennit`) are
pulled in automatically as core dependencies.

## Code Style

We follow [PEP 8](https://pep8.org/) with the following tools:

- **Formatter**: [Black](https://github.com/psf/black) (line length: 100)
- **Import sorting**: [isort](https://pycqa.github.io/isort/) (Black-compatible)
- **Type checking**: [mypy](http://mypy-lang.org/)
- **Linting**: Follow Black/isort conventions

### Format your code

```bash
black interpsuite/
isort interpsuite/
mypy interpsuite/
```

## Testing

We use [pytest](https://pytest.org/) for testing. The unit suite lives in
`interpsuite/tests/`. On a CPU-only machine it runs against small synthetic models in
about a minute. The DLBacktrace tests and one two-device test need a GPU and are skipped
without one; on a GPU machine the DLBacktrace tests download small models from the
Hugging Face Hub.

### Run all tests

```bash
pytest interpsuite/tests/ -v
```

### Run a specific test file

```bash
pytest interpsuite/tests/test_target.py -v
```

### Run with coverage

```bash
pytest interpsuite/tests/ --cov=interpsuite --cov-report=html
```

### Continuous integration

CI runs one job, `test` (`.github/workflows/ci.yml`): it installs the full stack with
CPU torch on Python 3.10 and 3.11 and runs `pytest interpsuite/tests/`. It must pass
before a PR is merged.

## Documentation

- Update docstrings for all public methods/classes
- Use NumPy-style docstrings
- Update README.md and the docs site (`docs/`) if adding new features
- Include usage examples in docstrings

Example docstring:

```python
def explain(self, model, inputs, target_spec):
    """
    Compute attributions for the given inputs.
    
    Parameters
    ----------
    model : torch.nn.Module
        The PyTorch model to explain
    inputs : Dict[str, torch.Tensor]
        Input tensors (e.g., input_ids, attention_mask)
    target_spec : TargetSpec
        Specification of what to explain
    
    Returns
    -------
    RawOutput
        Raw output from the attribution method
    """
```

## Adding a New Attribution Method

1. Create a new file in `interpsuite/core/methods/`
2. Implement the `AttributionMethod` interface
3. Return a `RawOutput` object with proper metadata
4. Add tests in `interpsuite/tests/`
5. Update `__init__.py` to export the new method
6. Document the method in README.md

Example:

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

`RawOutput` needs `values`, `method_name`, `target_scalar_value` and `metadata`. The
[docs contributing guide](docs/contributing/guide.md#adding-a-new-attribution-method) lists the rest of the contract.

## Questions?

Feel free to:
- Open an issue with the `[question]` label
- Check existing issues and discussions
- Read the documentation and examples

## Recognition

Contributors will be recognized in:
- The release notes (`docs/release-notes.md`)
- GitHub contributors page
- Commit history

Thank you for making InterpSuite better!
