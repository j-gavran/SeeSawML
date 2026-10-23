import pytest
from seesawml.scripts.renumber_piles import apply_renumbering, pile_files, plan_renumbering


def _make_piles(directory, indices):
    directory.mkdir(parents=True, exist_ok=True)
    for index in indices:
        (directory / f"p{index}.hdf5").write_text(f"pile {index} of {directory.name}")

    return directory


def _names(directory):
    return sorted(path.name for path in directory.iterdir())


def test_piles_are_ordered_by_index_not_by_name(tmp_path):
    directory = _make_piles(tmp_path / "train", [0, 1, 2, 10])

    assert [path.name for path in pile_files(directory)] == ["p0.hdf5", "p1.hdf5", "p2.hdf5", "p10.hdf5"]


def test_other_files_are_left_alone(tmp_path):
    directory = _make_piles(tmp_path / "train", [0, 1])
    (directory / "metadata.json").write_text("{}")

    assert [path.name for path in pile_files(directory)] == ["p0.hdf5", "p1.hdf5"]


def test_indices_run_on_across_directories(tmp_path):
    train = _make_piles(tmp_path / "train", range(4))
    val = _make_piles(tmp_path / "val", range(2))
    test = _make_piles(tmp_path / "test", range(3))

    renames, ranges = plan_renumbering([train, val, test], start=0)
    apply_renumbering(renames)

    assert _names(train) == ["p0.hdf5", "p1.hdf5", "p2.hdf5", "p3.hdf5"]
    assert _names(val) == ["p4.hdf5", "p5.hdf5"]
    assert _names(test) == ["p6.hdf5", "p7.hdf5", "p8.hdf5"]
    assert ranges[val] == range(4, 6)


def test_the_first_directory_is_untouched_when_it_already_starts_at_zero(tmp_path):
    train = _make_piles(tmp_path / "train", range(3))
    val = _make_piles(tmp_path / "val", range(2))

    renames, _ = plan_renumbering([train, val], start=0)

    for source, _ in renames:
        assert source.parent == val


def test_contents_follow_their_file(tmp_path):
    # a rename that mixed the piles up would be silent, the data still loads
    train = _make_piles(tmp_path / "train", range(3))
    val = _make_piles(tmp_path / "val", range(3))

    renames, _ = plan_renumbering([train, val], start=0)
    apply_renumbering(renames)

    assert (val / "p3.hdf5").read_text() == "pile 0 of val"
    assert (val / "p5.hdf5").read_text() == "pile 2 of val"


def test_overlapping_ranges_do_not_overwrite(tmp_path):
    # val is renumbered 2..4 while 2 is still one of its own names
    val = _make_piles(tmp_path / "val", [0, 1, 2])

    renames, _ = plan_renumbering([val], start=2)
    apply_renumbering(renames)

    assert _names(val) == ["p2.hdf5", "p3.hdf5", "p4.hdf5"]
    assert (val / "p2.hdf5").read_text() == "pile 0 of val"
    assert (val / "p4.hdf5").read_text() == "pile 2 of val"


def test_running_it_twice_changes_nothing(tmp_path):
    train = _make_piles(tmp_path / "train", range(3))
    val = _make_piles(tmp_path / "val", range(2))

    renames, _ = plan_renumbering([train, val], start=0)
    apply_renumbering(renames)

    again, _ = plan_renumbering([train, val], start=0)

    assert again == []


def test_a_directory_without_piles_raises(tmp_path):
    train = _make_piles(tmp_path / "train", range(2))
    empty = tmp_path / "val"
    empty.mkdir()

    with pytest.raises(RuntimeError, match=r"no p<index>.hdf5"):
        plan_renumbering([train, empty], start=0)


def test_a_missing_directory_raises(tmp_path):
    with pytest.raises(NotADirectoryError):
        plan_renumbering([tmp_path / "nope"], start=0)


def test_leftover_temporary_file_raises(tmp_path):
    val = _make_piles(tmp_path / "val", [0, 1])
    (val / "p2.hdf5.renumbering").write_text("interrupted")
    (val / "p2.hdf5").write_text("in the way")

    renames, _ = plan_renumbering([val], start=2)

    with pytest.raises(FileExistsError, match="interrupted run"):
        apply_renumbering(renames)
