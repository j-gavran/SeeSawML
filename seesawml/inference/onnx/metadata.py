"""ONNX model metadata generation and serialization.

Saves a ``_metadata.json`` alongside each exported ``.onnx`` file. This JSON
is the contract between the Python training pipeline and C++ inference
(TNAnalysis) — it contains everything needed to set up input buffers and
interpret outputs without inspecting the ONNX graph.

Metadata Fields
---------------
model_type : "flat" | "jagged"
    Whether the model expects a single 2D input or multiple 3D collections.
output : "probabilities" | "logits"
    What the output tensor represents. ``"probabilities"`` means sigmoid/softmax
    is already applied inside the ONNX graph; ``"logits"`` means raw model output.
inputs : list[str]
    Ordered ONNX input tensor names (e.g. ``["X_events", "X_electrons", "X_jets"]``).
    C++ code creates one buffer per name.
class_labels : dict[str, int]
    Mapping from class name to output index (e.g. ``{"signal": 0, "background": 1}``).
feature_names : dict[str, list[str]]
    Column names per collection in the exact order the model expects them.
    C++ fills input tensors by matching branch names to this list.
    For jagged models the last entry is the type field (e.g. ``"el_type"``).
max_objects : dict[str, int] | None
    Padding dimension per collection (e.g. ``{"jets": 10, "electrons": 4}``).
    Only present for jagged models.
scaling : dict | None
    When scaling is embedded via ``NNDatasetScaler`` this is ``null``.
    C++ passes raw features directly.
custom_groups : dict[str, list[str]] | None
    Class groupings for computing aggregated scores (e.g. ``{"ttH": ["ttH_bb", "ttH_cc"]}``).
met_indices : METIndices | None
    Indices into ``X_events`` for MET pt and phi. Only present when the model
    uses MET injection. C++ fills ``X_events[0] = met``, ``X_events[1] = metphi``.
"""

from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import torch
from f9columnar.utils.helpers import dump_json

from seesawml.models.utils import load_reports


@dataclass
class METIndices:
    """Indices for MET features in X_events tensor.

    Used by TNAnalysis to fill the X_events buffer with MET values.
    """

    pt: int
    phi: int


@dataclass
class MlMassInfo:
    """Audit trail: a fixed `mlmass` hypothesis is baked into the ONNX graph.

    Parametrized models normally take a per-event `mlmass` feature. When the
    export pins it to a fixed value the column in `X_events` is overwritten
    inside the graph, so downstream code can ignore the input branch — but
    must know that the score corresponds to a specific mass hypothesis.

    Attributes
    ----------
    value : float
        Mass (in GeV) constant-folded into the graph.
    feature_idx : int
        Column index in `X_events` that the graph overwrites.
    applied : bool
        Always ``True`` when this block is present.
    """

    value: float
    feature_idx: int
    applied: bool = True


@dataclass
class FocalCalibrationInfo:
    """Audit trail: Psi^gamma focal posterior correction is baked into the ONNX graph.

    The focal-loss posterior correction (Psi^gamma, arXiv:2011.09172) undoes the
    class-frequency distortion introduced by focal loss so that the exported
    graph already produces Bayes-optimal posteriors. This block is purely an
    audit trail so downstream analysis code can verify what it is looking at.

    Attributes
    ----------
    gamma : float
        Focal focusing parameter used at export; identical to the training gamma.
    applied : bool
        Always ``True`` when this block is present.
    """

    gamma: float
    applied: bool = True


@dataclass
class ONNXMetadata:
    """Metadata for ONNX model inference.

    Attributes
    ----------
    model_type : str
        Either "flat" or "jagged".
    output : str
        Output type: "probabilities" (scaling embedded) or "logits" (raw).
    inputs : list[str]
        Input tensor names (e.g., ["X"] or ["X_events", "X_jets", "X_leptons"]).
    class_labels : dict[str, int]
        Mapping from class name to label index.
    scaling : dict | None
        Scaling config (only for raw models without embedded scaling).
    feature_names : dict[str, list[str]]
        Feature names per collection in the order used by the model.
        Required for TNAnalysis to build features in the correct order.
    max_objects : dict[str, int] | None
        Maximum objects per collection for jagged models (e.g., {"jets": 15}).
    custom_groups : dict[str, list[str]] | None
        Custom class groupings for computing group-level scores (e.g., {"ttH": ["ttH_bb", "ttH_cc"]}).
    met_indices : METIndices | None
        Indices for MET features in X_events tensor (for MET injection models).
    focal_calibration : FocalCalibrationInfo | None
        Non-``None`` when the exported graph embeds the Psi^gamma focal-loss
        posterior correction. Informational — do not re-apply externally.

    """

    model_type: Literal["flat", "jagged"]
    output: Literal["probabilities", "logits"]
    inputs: list[str]
    class_labels: dict[str, int] = field(default_factory=dict)
    scaling: dict[str, Any] | None = None
    feature_names: dict[str, list[str]] = field(default_factory=dict)
    max_objects: dict[str, int] | None = None
    custom_groups: dict[str, list[str]] | None = None
    met_indices: METIndices | None = None
    focal_calibration: FocalCalibrationInfo | None = None
    ml_mass: MlMassInfo | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary, excluding None values and empty dicts."""
        d = asdict(self)
        return {k: v for k, v in d.items() if v is not None and v != {}}


def build_metadata(
    checkpoint_path: str,
    output_probabilities: bool,
    collection_names: list[str] | None = None,
    focal_gamma: float | None = None,
    ml_mass: float | None = None,
) -> ONNXMetadata:
    """Build ONNX metadata from checkpoint.

    Parameters
    ----------
    checkpoint_path : str
        Path to the model checkpoint.
    output_probabilities : bool
        Whether the model outputs probabilities (True) or raw logits (False).
    collection_names : list[str] | None
        Collection names for jagged models. None for flat models.
    focal_gamma : float | None
        Gamma baked into the ONNX graph for the Psi^gamma focal-loss posterior
        correction. ``None`` means no correction is applied; a non-``None`` value
        is recorded in the metadata's ``focal_calibration`` block.

    Returns
    -------
    ONNXMetadata
        Populated metadata object.

    Raises
    ------
    ValueError
        If feature columns cannot be found for any collection.

    """
    reports = load_reports(checkpoint_path, add_selection=True)
    selection = reports.get("selection", {})
    is_jagged = collection_names is not None

    # Determine model type and inputs
    model_type: Literal["flat", "jagged"] = "jagged" if is_jagged else "flat"
    if is_jagged and collection_names:
        inputs = [f"X_{name}" for name in collection_names]
    else:
        inputs = ["X"]

    # Output type
    output: Literal["probabilities", "logits"] = "probabilities" if output_probabilities else "logits"

    # Class labels
    class_labels: dict[str, int] = {}
    raw_labels = reports.get("class_labels")
    if raw_labels:
        try:
            class_labels = {str(k): int(v) for k, v in raw_labels.items()}
        except Exception:
            logging.warning("Failed to parse class_labels from checkpoint.", exc_info=True)

    particle_prefix_map = {"jets": "jet", "electrons": "el", "muons": "mu", "taus": "tau"}

    # Feature names (always populated - required for TNAnalysis dynamic ordering)
    feature_names: dict[str, list[str]] = {}
    if is_jagged and collection_names:
        for coll_name in collection_names:
            coll_sel = selection.get(coll_name, {})
            cols = coll_sel.get("offset_used_columns", [])
            if not cols:
                raise ValueError(
                    f"No feature columns found for collection '{coll_name}'. Ensure the checkpoint has selection info.",
                )
            # Append type field (always last column in ONNX model input)
            prefix = particle_prefix_map.get(coll_name)
            if prefix:
                type_field = f"{prefix}_type"
                cols = list(cols) + [type_field]  # Create new list, don't modify original
            feature_names[coll_name] = cols
    else:
        events_sel = selection.get("events", {})
        cols = events_sel.get("offset_used_columns", [])
        if not cols:
            raise ValueError("No feature columns found for 'events'. Ensure the checkpoint has selection info.")
        feature_names["events"] = cols

    # Scaling is handled by NNDatasetScaler inside the model — no external config needed.
    scaling: dict[str, Any] | None = None

    # Max objects per collection (for jagged models)
    max_objects: dict[str, int] | None = None
    if is_jagged and collection_names:
        max_objects = {}
        for coll_name in collection_names:
            coll_sel = selection.get(coll_name, {})
            n_obj = coll_sel.get("n_objects")
            if n_obj is not None:
                max_objects[coll_name] = int(n_obj)

    # Load checkpoint for additional info (custom_groups, MET spec)
    custom_groups: dict[str, list[str]] | None = None
    met_indices: METIndices | None = None

    loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    hyper_params = loaded.get("hyper_parameters", {})
    dataset_conf = hyper_params.get("dataset_conf", {})

    raw_groups = dataset_conf.get("custom_groups") or dataset_conf.get("scores")
    if raw_groups:
        custom_groups = {str(k): list(v) for k, v in dict(raw_groups).items()}
        logging.info(f"  Found custom_groups: {list(custom_groups.keys())}")

    # X_events resolution for jagged models. Two ways the model may need it:
    # - Flat events features in the selection (e.g. parametrized `mlmass`) —
    #   `feature_names["events"]` is the full ordered column list.
    # - MET injection — `X_events` is a fixed (B, 2) [met, metphi] tensor.
    # The flat-features path takes precedence: if both are present, the events
    # selection already includes met/metphi and the flat embedder consumes them.
    if is_jagged:
        events_used_cols = list(selection.get("events", {}).get("offset_used_columns", []))
        _, has_met = _extract_met_indices(loaded)

        if events_used_cols:
            feature_names["events"] = events_used_cols
            inputs = ["X_events"] + inputs
            logging.info(f"  Found flat events features: X_events={events_used_cols}")
            if has_met:
                met_pt_idx = next((i for i, c in enumerate(events_used_cols) if c == "met"), -1)
                met_phi_idx = next((i for i, c in enumerate(events_used_cols) if c == "metphi"), -1)
                if met_pt_idx >= 0 and met_phi_idx >= 0:
                    met_indices = METIndices(pt=met_pt_idx, phi=met_phi_idx)
                    logging.info(f"  MET injection: pt idx={met_pt_idx}, phi idx={met_phi_idx}")
                else:
                    logging.warning("MET injection enabled but `met`/`metphi` not found in the events selection.")
        elif has_met:
            # MET-only path: no flat events features in the selection, only MET injection.
            feature_names["events"] = ["met", "metphi"]
            met_indices = METIndices(pt=0, phi=1)
            inputs = ["X_events"] + inputs
            logging.info("  Found MET injection: X_events=[met, metphi]")
            logging.info(f"  Added X_events to inputs: {inputs}")

    focal_info: FocalCalibrationInfo | None = (
        FocalCalibrationInfo(gamma=float(focal_gamma)) if focal_gamma is not None else None
    )

    ml_mass_info: MlMassInfo | None = None
    if ml_mass is not None:
        events_cols = list(selection.get("events", {}).get("offset_used_columns", []))
        feature_idx = next((i for i, c in enumerate(events_cols) if "mlmass" in c), -1)
        if feature_idx < 0:
            logging.warning("ml_mass was set but no `mlmass` column was found in the events selection.")
        else:
            ml_mass_info = MlMassInfo(value=float(ml_mass), feature_idx=feature_idx)
            logging.info(f"  Recording ml_mass hypothesis in metadata: {ml_mass} GeV (events idx={feature_idx})")

    return ONNXMetadata(
        model_type=model_type,
        output=output,
        inputs=inputs,
        class_labels=class_labels,
        scaling=scaling,
        feature_names=feature_names,
        max_objects=max_objects,
        custom_groups=custom_groups,
        met_indices=met_indices,
        focal_calibration=focal_info,
        ml_mass=ml_mass_info,
    )


def _extract_met_indices(loaded: dict[str, Any]) -> tuple[METIndices | None, bool]:
    """Extract MET indices from loaded checkpoint.

    Parameters
    ----------
    loaded : dict
        Loaded checkpoint dictionary.

    Returns
    -------
    tuple[METIndices | None, bool]
        (met_indices, has_met) - METIndices if found, None otherwise, and bool indicating presence.

    """
    try:
        # Check model_conf for particle_attention with met config
        hyper_params = loaded.get("hyper_parameters", {})
        model_conf = hyper_params.get("model_conf", {})
        arch_config = model_conf.get("architecture_config", {})
        particle_attention = arch_config.get("particle_attention", {})

        # Get met config from nested met: block
        met_block = particle_attention.get("met", {})
        if not met_block.get("enabled", False):
            return None, False

        # MET ONNX export always uses [met, metphi] → indices 0, 1
        return METIndices(pt=0, phi=1), True

    except Exception:
        logging.warning("Could not extract MET indices from checkpoint.")
        return None, False


def save_metadata(
    checkpoint_path: str,
    model_save_name: str,
    onnx_dir: str,
    output_probabilities: bool,
    collection_names: list[str] | None = None,
    focal_gamma: float | None = None,
    ml_mass: float | None = None,
) -> dict[str, Any]:
    """Build and save ONNX metadata to JSON file.

    Parameters
    ----------
    checkpoint_path : str
        Path to the model checkpoint.
    model_save_name : str
        Base name for the metadata file.
    onnx_dir : str
        Directory to save metadata.
    output_probabilities : bool
        Whether the model outputs probabilities (True) or raw logits (False).
    collection_names : list[str] | None
        Collection names for jagged models.
    focal_gamma : float | None
        Non-``None`` when the ONNX graph bakes in the Psi^gamma focal-loss
        posterior correction; recorded in the saved JSON for downstream audit.

    Returns
    -------
    dict
        The saved metadata dictionary.

    Raises
    ------
    ValueError
        If feature columns cannot be found for any collection.

    """
    metadata = build_metadata(
        checkpoint_path=checkpoint_path,
        output_probabilities=output_probabilities,
        collection_names=collection_names,
        focal_gamma=focal_gamma,
        ml_mass=ml_mass,
    )

    metadata_dict = metadata.to_dict()
    save_path = os.path.join(onnx_dir, f"{model_save_name}_metadata.json")
    dump_json(metadata_dict, save_path)
    logging.info(f"Saved ONNX metadata to {save_path}")

    return metadata_dict
