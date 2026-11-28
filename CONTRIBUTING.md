# Contributing

Use Linux and Python 3.11 or newer. Create a virtual environment and run:

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
ruff check src tests scripts
python -m build
```

Keep collectors read-only and bounded by a timeout. Do not run inference,
restart services or deploy models from health probes. Missing metrics must
remain unavailable rather than being shown as successful zero measurements.

For fixes, include a reproduction and regression coverage. Test relevant live
collectors when hardware is available and state what you could not verify.
Before sharing screenshots, logs or fixtures, remove private hostnames, paths,
session text and credentials. The local privacy scan is a helper, not a proof
that a file is safe to publish.

Open an issue or a focused pull request. AI-assisted contributions are welcome;
the contributor remains responsible for reviewing the code and reporting actual
validation results.
