# Documentation Guide

### Style

Code is documented using the [Numpy Python Style Guide](https://numpydoc.readthedocs.io/en/latest/format.html). Please follow this style guide when documenting code. All the code documentation is automatically extracted and added to the documentation using [mkdocstrings](https://mkdocstrings.github.io/python/) from the submodule.

### Zensical

[Zensical](https://zensical.org/) is a modern static site generator designed to simplify building and maintaining project documentation, built by the creators of Material for MkDocs. Documentation source files are written in Markdown, and configured with `zensical.toml`. All documentation in the source files is added using [mkdocstrings](https://mkdocstrings.github.io/python/).

### Building

To locally build the documentation, run:

```bash
zensical build
```

and to serve the documentation locally, run:

```bash
zensical serve -a localhost:8000
```

!!! note "Zensical cache"
    You may need to clear Zensical's cache under `.cache` to see changes to the documentation. If you see stale content, try deleting the `.cache` directory and rebuilding.

### Deployment

The documentation is deployed to GitLab Pages with the configuration in `.gitlab-ci.yml`. Deployment is triggered on every push to any branch. More information can be found [here](https://how-to.docs.cern.ch/).

### Analytics

This site uses [GoatCounter](https://www.goatcounter.com/) for anonymous, cookie‑free analytics.
