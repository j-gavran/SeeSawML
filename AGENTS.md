# SeeSawML

PyTorch Lightning toolkit for HEP analyses, driven from YAML through Hydra and used as
`modules/SeeSawML` in an analysis repo. Datasets and collation come from F9Columnar, not from here.

These guidelines trade speed for caution. For a trivial task, use judgment. Every rule is a
default, not a goal.

## Setup

Before running anything, find the analysis repo's setup script (template: `config.sh`)
and source it. It exports the `ANALYSIS_ML_*` variables and activates the `uv` venv. Commands and
flags are in `docs/start/run.md`, variables in `docs/start/environment.md`.

- `seesawml info` lists the registered backbones, tasks, trackers and processors. New components
  register through `seesawml/registry.py`.
- `seesawml yaml-config --save-path /tmp/resolved.yaml` resolves the whole config tree without
  data. Use it to catch a missing group or a bad interpolation.

## 1. Think before coding

**Do not assume. Do not hide confusion. Surface the tradeoffs.**

- Read enough of the surrounding module and its tests to understand what the change touches.
  Read more as the risk grows.
- State your assumptions. If the request has several readings or something is unclear, name
  exactly what and ask. Do not pick one silently.
- If a simpler approach exists, say so and push back.
- Physics assumptions fail silently: momentum units (MeV or GeV), negative event weights, padded
  objects behind a mask. Check them in the code, do not assume them.

## 2. Simplicity first

**The minimum code that solves the problem. Nothing speculative.**

- No features, config keys or "flexibility" nobody asked for.
- No helper with one caller, no base class with one subclass, no unused parameters.
- No error handling for cases that cannot happen.
- If 200 lines could be 50, rewrite it. Would a senior engineer call it overcomplicated?
- Simple must not mean slow. A slowdown needs a reason and a benchmark.

## 3. Surgical changes

**Touch only what you must. Clean up only your own mess.**

- Every changed line traces to the request.
- Do not "improve" adjacent code, comments or formatting. Do not refactor what is not broken.
- Match the existing style, even where you would write it differently.
- Remove the imports, variables and functions your change orphaned. Pre-existing dead code:
  mention it, do not delete it.
- Never commit or push. Ask, and let the author do it.

## 4. Goal-driven execution

**Turn the task into a check, then loop until it passes.**

- Fix a bug: write a test that reproduces it, then make it pass.
- Add validation: write tests for the invalid inputs, then make them pass.
- Refactor: the same tests pass before and after.
- Speed up: benchmark before and after, report both numbers.

For multi-step work, state a short plan first:

```text
1. <step> -> verify: <check>
2. <step> -> verify: <check>
```

A strong check lets you work alone. "Make it work" needs constant clarification.

## Style

- Prefer OOP for stateful components: keep state and the logic that uses it in one class, and
  share behaviour through a base class (`Backbone`, `Task`, `TrackerTask`). Stateless math and
  small utilities stay plain functions. Split classes across files rather than piling them into
  one.
- Annotate every function. Use `list[int]` and `X | None`, never `List` or `Optional`.
- Absolute imports only. `from __future__ import annotations` only for a forward reference.
- Log with `from seesawml.utils.logging import logger` and f-strings: `logger.info(f"...")`.
- Explicit `for` loops once a comprehension needs arithmetic, nesting or a condition. No clever
  one-liners like `einsum` or `next(iter(x.values()))`.
- YAML keys arrive as `__init__` keyword arguments. Cast them explicitly (`int(dim)`) and validate
  them there.
- Runtime checks are `if` plus `raise`, never `assert`. Signal a failure by raising, not by
  returning `None`. A result that can legitimately be missing returns `X | None`.
- Error messages are short and concise: one sentence that names the bad value and what was wrong.
- No `try`/`except` unless you can handle the error right there. A broad `except Exception` only
  where one failure must not stop the run.
- Numpy-style docstrings, one line in imperative mood with single backticks. A `Parameters` block
  only when the signature is not enough. No semicolons or em dashes.
- Comments are short and say why. Tensor shapes go inline:
  `f = one_hot.mean(dim=0)  # (n_experts,)`.
- Python files are plain ASCII: write `sigma` or `->`, not Greek letters or arrows.
- One module, one job.

## Before saying done

- Tests cover the edges that bite: one source vs many, a modality with no objects, a batch of one,
  padded vs varlen layout, zero and negative weights.
- New tests go in `tests/<area>/`. A new test file must be added to the matrix in
  `.gitlab/.ci-test.yaml`, or CI never runs it.
- Document in `docs/` what a user can see: new or changed behaviour, config keys, commands and
  public APIs. Say what it does, why it is needed and how to use it, in short, plain sentences
  for a first-time reader. Internal changes need no docs unless they make existing docs wrong.
- A new YAML key gets a row in `docs/config/<group>.md`, a new module a `::: seesawml.<module>`
  block in `docs/api/<area>/`.

Check in proportion to the change:

- Python: `ruff check`, `ruff format`, `mypy` and the relevant `pytest` pass. Run the narrowest
  tests first, then widen.
- Config: `seesawml yaml-config` resolves.
- Docs only: `zensical build` succeeds.
- Never claim a pass you did not see. If a check could not run (missing data, no GPU, no venv),
  say why.

Reread the diff as a stranger, then end with a short report:

- What changed, and why.
- What ran, and the result.
- What is unverified or risky.
- What you left out on purpose.
