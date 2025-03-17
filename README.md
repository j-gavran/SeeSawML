# SeeSaw Machine Learning Repository

This repository contains machine learning analysis code for the SeeSaw project.

## Setup

### Installation

1. Make a virtual environment:

	```shell
	python3 -m venv venv
	```

2. Activate it:

	```shell
	source venv/bin/activate
	```

3. Install the package as:

	```shell
	python -m pip install -e .
	```

	This will install the necessary packages and make [f9columnar](https://gitlab.cern.ch/ijs-f9-ljubljana/F9Columnar) available to you by `import`-ing.

4. To export the environment settings, use

	```shell
	source setup.sh
	```

### Formatting and linting

Formatting is done with [black](https://github.com/psf/black) and linting with [flake8](https://github.com/PyCQA/flake8). When in VSCode type `Ctrl+Shift+X` to open extensions. Type `@recommended` and install all workspace recommended extensions. To check the settings go to `.vscode/settings.json`.

### Type checking

All Python code should ideally be type-hinted and checked with [mypy](https://mypy.readthedocs.io/en/stable/).

To run it on the codebase, use:

```bash
mypy --install-types --ignore-missing-imports .
```

### pre-commit setup

To install pre-commit hooks, run:

```bash
pre-commit install
```

Now pre-commit will run automatically on git commit. To run pre-commit manually on all files, use:

```bash
pre-commit run --all-files
```
