HDF5 conversion configuration options are defined in the `convert_config.yaml` file located in the `signal/` and `fakes/` directories under the `convert_config` field.

!!! Note "Input File Format"
    HDF5 converter is designed to work with TNAnalysis preselection ROOT files. Ensure that the input files are in the correct format before using the converter. If your files come from a different source, you may need to preprocess them to match the expected structure.

!!! Tip "Creating Custom HDF5 Datasets"
    Custom HDF5 dataset can be easily created using the [`F9Columnar`](https://gitlab.cern.ch/ijs-f9-ljubljana/F9Columnar) library. This allows anyone to create custom HDF5 datasets from any ROOT files by writing some Python code. An example for ATLAS Open Data can be found [here](https://gitlab.cern.ch/ijs-f9-ljubljana/SeeSawML/-/blob/main/seesaw/fakes/dataset/hdf5_opendata_converter.py?ref_type=heads). For more details, refer to the F9Columnar README.


## Dataset Configuration

Dataset configurations are imported from the `hdf5_config/` directory into the `convert_config.yaml` files.

### Signal Dataset Configuration

- `signal_label: str`: Label used to identify signal events in the dataset in the case of binary classification.
- `labels: list[str]`: List of all class labels in the dataset for multi-class classification.
- `flat: dict[str, list[str]]`: Configuration for flat features.
    - `extra_input: list[str]`: Additional flat features to be used as input, but not as output.
    - `output: list[str]`: Flat features to be used as output.
    - `extra_output: list[str]`: Additional flat features to be stored in the dataset that are not in the input files.
- `jagged: dict[str, dict[str, list[str] | int | float]]`: Configuration for jagged features.
    - `<object_name>: str`: Name of the jagged object (e.g., jets, electrons).
        - `output: list[str]`: List of jagged features to be used as output.
        - `extra_input: list[str]`: Additional jagged features to be used as input, but not as output.
        - `max_length: int`: Maximum length to truncate the jagged array at.
        - `pad_value: float`: Value used to pad the jagged array to the maximum length.
- `enforce_types: dict[str, str]`: Dictionary specifying the data types to enforce for certain features.
- `scale: dict[str, float]`: Dictionary specifying scaling factors features. Useful for unti conversion (e.g., MeV to GeV).
- `custom_chunk_shapes: dict[str, int]`: Custom chunk shapes for different labels to optimize HDF5 storage.

!!! Example "Example Signal Dataset Configuration"
    Two lepton signal vs background dataset configuration example:
    ```yaml
    labels:
      - typeIIseesaw_fast_1000
      - typeIIseesaw_fast_1100
      - typeIIseesaw_fast_1200
      - typeIIseesaw_fast_1300
      - typeIIseesaw_fast_1400
      - typeIIseesaw_fast_1500
      - ttbar_inclusive
      - singletop_inclusive
      - raretop
      - ttH
      - ttW
      - ttZ
      - Zjets
      - Wjets
      - dijet
      - diboson
      - data
    flat:
      extra_input:
        - eventWeight
      output:
        - ptl1
        - ptl2
        - etal1
        - etal2
        - phil1
        - phil2
        - mll
        - njets
        - nwhbosons
        - mlmass
      extra_output:
        - weights
        - sig_type
        - label_type
    jagged:
      jets:
        output:
          - jet_e
          - jet_pt
          - jet_eta
          - jet_phi
          - jet_ftag_quantile
        max_length: 5
        pad_value: 999.0
      electrons:
        output:
          - el_charge
          - el_pt
          - el_eta
          - el_phi
        extra_input:
          - el_type
        max_length: 2
        pad_value: 999.0
      muons:
        output:
          - mu_charge
          - mu_pt
          - mu_eta
          - mu_phi
        extra_input:
          - mu_type
        max_length: 2
        pad_value: 999.0
    enforce_types:
      njets: int64
      nwhbosons: int64
      el_charge: int64
      mu_charge: int64
    scale:
      jet_e: 1e-3
      jet_pt: 1e-3
      el_pt: 1e-3
      mu_pt: 1e-3
    custom_chunk_shapes:
      typeIIseesaw_1000: 32
      typeIIseesaw_1100: 32
      typeIIseesaw_1200: 32
      typeIIseesaw_1300: 32
      typeIIseesaw_1400: 32
      typeIIseesaw_1500: 32
    ```

    HDF5 file structure created from the above configuration:

    ![HDF5 Structure](../images/hdf5_struct.png)


!!! Tip "How to Inspect HDF5 Files"
    You can inspect created HDF5 files online using [myHDF5viewer](https://myhdf5.hdfgroup.org/help). There is also a vscode extension [H5Web](https://marketplace.visualstudio.com/items?itemName=h5web.vscode-h5web) that allows you to view HDF5 files directly in vscode.

### Fakes Dataset Configuration

- `particle_type: str`: Type of particle for the fakes dataset (e.g., electrons, muons).
- `data: list[str]`: List of data features to be used.
- `mc: list[str]`: List of MC features to be used.
- `output: list[str]`: List of features to be used as output.
- `enforce_types: dict[str, str]`: Dictionary specifying the data types to enforce for certain features.
- `scale: dict[str, float]`: Dictionary specifying scaling factors features. Useful for unti conversion (e.g., MeV to GeV).

## Converter Settings

- `ntuples_dir: str | None`: Directory containing input ROOT files. If set to `null`, the converter will look for ROOT files in `ANALYSIS_ML_NTUPLES_DIR`.
- `key: str`: Directory key in the ROOT files to read branches from.
- `output_dir: str | None`: Directory where to save the converted HDF5 files. If set to `null`, the converter will save files in `ANALYSIS_ML_DATA_DIR`.
- `step_size: int`: Number of events to process in each step at once when reading from a ROOT file.
- `num_workers: int`: Number of worker processes to use for parallel processing. Set to `-1` to use all available CPU cores.
- `n_piles: int`: Number of HDF5 piles to create. Data will be distributed evenly across these piles.
- `chunk_shape: int`: Number of events to be saved to each pile in one write operation.
- `multiprocessing_context: str`: Multiprocessing context to use. Options are `fork`, `spawn`, or `forkserver`. Default is `fork`. See [Python multiprocessing docs](https://docs.python.org/3/library/multiprocessing.html#contexts-and-start-methods) for more details.
- `pile_assignment: str`: Method to assign events to piles. Options are `random` (random assignment) or `deque` (round-robin assignment).
- `use_varlen: bool`: If set to `true`, jagged arrays are stored in variable-length (packed) format instead of the default padded format. Default is `false`.

!!! Info "What is a Pile?"
    Pile is a small HDF5 file that contains a subset of the entire dataset. Multiple piles are created to allow for efficient data loading and parallel processing during training. Each pile contains a shuffled portion of events from the original ROOT files.

### Variable-Length Storage

The `use_varlen` option controls how jagged (variable-length) arrays such as jet or lepton collections are stored in HDF5 files. There are two storage modes:

**Padded mode** (`use_varlen: false`, default): Jagged arrays are padded to a fixed `max_length` and stored as 2D arrays with shape `(n_events, max_length)`. Shorter sequences are filled with the configured `pad_value`. This is the standard format and is compatible with all downstream training pipelines.

**Variable-length mode** (`use_varlen: true`): Jagged arrays are flattened into a 1D packed array, with an additional cumulative-lengths dataset (`<name>_culens`) that stores offsets for reconstructing each event's sequence. For example, a jets object produces two datasets:

- `jets`: shape `(total_elements,)` &mdash; all jet features concatenated across events.
- `jets_culens`: shape `(n_events + 1,)` &mdash; cumulative offsets where event `i` spans `jets[culens[i]:culens[i+1]]`.

This format avoids wasting storage on padding and preserves the true sequence lengths, which can be beneficial for transformer-based models that use attention masking.

!!! Note "When to Use Variable-Length Storage"
    Variable-length storage is most useful when the number of objects per event varies significantly and the `max_length` would otherwise cause substantial padding overhead. If object counts are relatively uniform, padded storage is simpler and equally efficient. Another advantage of variable-length inputs is that it allows the use of varlen attention.

### Signal Specific Settings

- `same_sign_leptons: bool`: Filters pairs of same sign leptons when set to `true`. Useful for analyses focusing on same-sign dilepton events.
- `disable_other_label: bool`: If set to `true`, will ignore input files that do not contain the specified `labels`. If `false`, will include all input files and assign the `other` label to events not matching the specified `labels`. By default, it is set to `false`.

!!! Example "Example Converter Settings"
    Same sign two lepton signal vs background dataset converter settings example:
    ```yaml
    convert_config:
      ntuples_dir: null
      key: NOSYS/physics
      output_dir: null
      max_files: null
      step_size: 65536
      num_workers: -1
      n_piles: 512
      chunk_shape: 128
      multiprocessing_context: fork
      pile_assignment: random
      same_sign_leptons: true
    ```

### Fakes Specific Settings

- `merge_piles: bool`: If set to `true`, all created piles will be contained in a single HDF5 file instead of multiple piles.
- `njets_cut: list[int] | None`: Minimum and maximum number of jets to filter events.
- `met_cut: list[float] | None`: Minimum and maximum missing transverse energy to filter events.
- `mT_cut: list[float] | None`: Minimum and maximum transverse mass to filter events.
- `scale_wzjets: bool`: Whether to scale WZ+jets background events.
- `crack_veto: bool`: Whether to apply crack veto on electron eta.
