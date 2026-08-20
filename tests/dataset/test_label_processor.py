import pytest

from seesawml.preprocessing.source_processors import LabelProcessor


def _label_for(processor: LabelProcessor, file_path: str) -> int:
    processor.reports = {"file_path": file_path}
    return processor._get_label()


def test_plain_labels_match_exact_and_regex() -> None:
    processor = LabelProcessor(labels=["ttH_cc", r"ttbar_\w+"], other_label=False)

    assert _label_for(processor, "/data/ttH_cc.Nominal.root") == 0
    assert _label_for(processor, "/data/ttbar_enhanced.Nominal.root") == 1


def test_label_patterns_keep_readable_class_names() -> None:
    processor = LabelProcessor(
        labels=["signal", "background"],
        label_patterns={
            "signal": [r"signal_typeIIseesaw_fast_\d+"],
            "background": [r"diboson_EW|Zjets", "othertop"],
        },
    )

    assert _label_for(processor, "/data/signal_typeIIseesaw_fast_1000.Nominal.root") == 0
    assert _label_for(processor, "/data/diboson_EW.Nominal.root") == 1
    assert _label_for(processor, "/data/Zjets.Nominal.root") == 1
    assert _label_for(processor, "/data/othertop.Nominal.root") == 1


def test_label_patterns_respect_label_order() -> None:
    # the first matching label wins, patterns do not change the class order
    processor = LabelProcessor(
        labels=["signal", "background"],
        label_patterns={"signal": [r"signal_\d+"], "background": [r".*"]},
    )

    assert _label_for(processor, "/data/signal_500.Nominal.root") == 0
    assert _label_for(processor, "/data/Zjets.Nominal.root") == 1


def test_label_patterns_unknown_key_raises() -> None:
    with pytest.raises(ValueError, match="is not an entry of"):
        LabelProcessor(labels=["signal"], label_patterns={"typo": ["signal_.*"]})


def test_unmatched_file_raises_without_skip() -> None:
    processor = LabelProcessor(
        labels=["signal"],
        label_patterns={"signal": [r"signal_\d+"]},
    )

    with pytest.raises(RuntimeError, match="no match for dataset"):
        _label_for(processor, "/data/Zjets.Nominal.root")


def test_unmatched_file_skips_with_skip_unmatched() -> None:
    processor = LabelProcessor(
        labels=["signal"],
        label_patterns={"signal": [r"signal_\d+"]},
        skip_unmatched=True,
    )

    assert _label_for(processor, "/data/Zjets.Nominal.root") == LabelProcessor._NO_LABEL
