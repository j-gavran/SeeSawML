# SeeSaw Machine Learning Repository

This repository contains machine learning code for the SeeSaw analysis.

## Setup

Use as a submodule of your analysis repository.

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
	python -m pip install SeeSawML[dev,jupyter] -e <path_to_this_repository>
	```

4. To export the environment settings, modify your `setup.sh`, and use

	```shell
	source setup.sh
	```

### pre-commit setup

To install [pre-commit](https://pre-commit.com/), run:

```shell
pre-commit install
```

This includes some standard checks alongside `black`, `isort`, `flake8`, `mypy` and `yamlfix` hooks. Pre-commit will automatically run these on staged files before committing.

Before pushing to the repository, make sure that all checks pass. After you push to your branch, CI/CD will run the same checks on all files. If any of them fail, the pipeline will fail, and you will need to fix the issues before merging your branch into main. You can also run all checks locally by running:

```shell
pre-commit run --all-files
```
