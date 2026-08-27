import awkward as ak
import numpy as np
import pytest

from seesawml.preprocessing.source_processors import ConstantBranchesProcessor


def _arrays() -> ak.Array:
    return ak.Array({"part_pt": [[1.0, 2.0], [], [3.0]], "jet_pt": np.array([10.0, 20.0, 30.0], dtype=np.float32)})


def test_flat_and_jagged_constants() -> None:
    processor = ConstantBranchesProcessor(flat={"w": 1.0, "y": -1}, jagged={"part_charge": 0.0}, like="part_pt")
    out = processor.run(_arrays())["arrays"]

    assert out["w"].tolist() == [1.0, 1.0, 1.0]
    assert out["y"].tolist() == [-1.0, -1.0, -1.0]
    assert out["part_charge"].tolist() == [[0.0, 0.0], [], [0.0]]
    assert str(out["part_charge"].type) == "3 * var * float32"
    assert str(out["w"].type) == "3 * float32"


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="give"):
        ConstantBranchesProcessor()

    with pytest.raises(ValueError, match="need `like`"):
        ConstantBranchesProcessor(jagged={"a": 0.0})

    with pytest.raises(RuntimeError, match="not in arrays"):
        ConstantBranchesProcessor(jagged={"a": 0.0}, like="nope").run(_arrays())
