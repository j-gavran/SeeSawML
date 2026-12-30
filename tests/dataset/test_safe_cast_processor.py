import awkward as ak
import numpy as np
import pytest
from f9columnar.utils.helpers import INVALID_CATEG_TOKEN
from seesawml.preprocessing.source_processors import SafeCastProcessor


def _arrays() -> ak.Array:
    return ak.Array({"part_charge": [[1.0, np.nan], [], [np.inf]], "part_flag": [[1.0, 0.0], [], [1.0]]})


def test_invalid_values_become_the_marker_of_the_dtype() -> None:
    integers = SafeCastProcessor({"part_charge": "int32", "part_flag": "int8"}).run(_arrays())["arrays"]
    floats = SafeCastProcessor({"part_charge": "float32"}).run(_arrays())["arrays"]

    assert integers["part_charge"].tolist() == [[1, INVALID_CATEG_TOKEN], [], [INVALID_CATEG_TOKEN]]
    assert integers["part_flag"].tolist() == [[1, 0], [], [1]]
    assert np.isnan(ak.flatten(floats["part_charge"])).tolist() == [False, True, True]


@pytest.mark.parametrize("dtype", ["int8", "uint8", "int16"])
def test_a_small_integer_refuses_invalid_values(dtype: str) -> None:
    with pytest.raises(ValueError, match=f"does not fit into {dtype}"):
        SafeCastProcessor({"part_charge": dtype}).run(_arrays())
