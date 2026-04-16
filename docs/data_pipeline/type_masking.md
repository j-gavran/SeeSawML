# Particle Validity Masking

Validity masking controls which particles (jets, electrons, muons) participate in model attention during training. The HDF5 writer computes a per-slot boolean `valid` column that marks each particle as valid or invalid based on reconstruction quality (e.g., Tight vs Loose). This column flows through the dataloader and is used directly by the model to build attention masks.

## Overview

Validity is determined at HDF5 conversion time via `valid_type_values` in the HDF5 config. The writer produces a `valid` column per jagged object that is `True` for real particles matching the quality criteria and `False` for padding or invalid types. At training time, the model receives `valid` tensors directly — no runtime type-field comparison is needed.

## Configuration

### HDF5 Conversion Config

Each jagged object in `hdf5_config/*.yaml` accepts two keys that control the `valid` column:

| Key | Type | Description |
|-----|------|-------------|
| `type_field` | `str` | Name of the branch that holds the reconstruction quality flag (e.g. `jet_type`). Must also appear in `output` or `extra_input`. |
| `valid_type_values` | `list[int]` | Which integer values of `type_field` count as valid (e.g. `[2]` for Tight). |

Both keys must be present for type-based validity. If either is omitted, the `valid` column marks only non-padded slots.

Example from `ml_config/SeeSawML/signal/hdf5_config/ttHcc_2L.yaml`:

```yaml
pad_value: &pad_value 999.0

jagged:
  jets:
    output:
      - jet_e
      - jet_pt
      - jet_eta
      - jet_phi
      - jet_ftag_quantile
    extra_input:
      - jet_type              # loaded so the writer can read it
    max_length: 15
    pad_value: *pad_value
    type_field: jet_type       # branch to check
    valid_type_values: [2]     # only Tight jets (type=2) are valid

  electrons:
    output:
      - el_pt
      - el_eta
      - el_phi
    extra_input:
      - el_type
    max_length: 2
    pad_value: *pad_value
    type_field: el_type
    valid_type_values: [2]

  muons:
    output:
      - mu_pt
      - mu_eta
      - mu_phi
    extra_input:
      - mu_type
    max_length: 2
    pad_value: *pad_value
    type_field: mu_type
    valid_type_values: [2]
```

The HDF5 writer uses `type_field` and `valid_type_values` to compute the `valid` column:

- A slot is `True` if it holds real data **and** `type_field in valid_type_values`.
- Padded slots are always `False`.
- If no `type_field`/`valid_type_values` are configured, `valid` simply marks non-padded slots as `True`.

!!! Note "Type Value Conventions"
    Common type values in ATLAS:

    - `0`: No ID
    - `1`: Loose
    - `2`: Tight

    Check your ntuple documentation for exact definitions.

## How It Works

### Batch Structure

The dataloader returns batches where each particle collection provides a `valid` tensor via the `y_aux` field:

```python
batch[0][object_name] = {
    "X":     ...,  # Feature tensor (batch, max_objects, n_features)
    "y":     ...,  # Labels (None for particles)
    "w":     ...,  # Weights (None for particles)
    "y_aux": ...,  # Valid mask (batch, max_objects) - boolean
}
```

### Mask Usage

The `valid` tensors are passed directly to `JaggedPreprocessor.forward()`:

```python
# In JaggedPreprocessor._padding_forward()
# valid[t] is True for real/valid particles, False for padded/invalid
jagged_mask = ~valid[t]  # invert: True = masked out in attention
```

In the variable-length (varlen) path, invalid particles are filtered out before processing:

```python
# In JaggedPreprocessor._varlen_forward()
x_full = x_full[valid[t]]  # keep only valid particles
```

The resulting boolean mask is used in transformer attention:

- `True` = particle is **masked** (invalid/padded, excluded from attention)
- `False` = particle is **valid** (included in attention computation)

!!! Warning "Attention Mask Convention"
    PyTorch attention uses `True = masked out`. This is the opposite of some other frameworks where `True = attend to`.

### Backwards Compatibility

For HDF5 files written before the `valid` column existed, the dataloader falls back to deriving validity from padding: a slot is considered valid if not all features equal the pad value. In the varlen case (no padding), all packed particles are treated as valid.
