from dataclasses import dataclass

from seesawml.datasets.sources import (
    CernOpenDataSource,
    HuggingFaceSource,
    InvenioSource,
    Source,
    ZenodoSource,
)


@dataclass(frozen=True)
class Dataset:
    name: str
    description: str
    reference: str
    sources: list[Source]
    extract_archives: bool = False


_DATASETS = [
    Dataset(
        name="top",
        description=(
            "Top quark tagging reference dataset: 2M jets (1.2M train, 400k val, 400k test) as pandas HDF5 "
            "tables with up to 200 constituent four-vectors. Delphes, ATLAS card."
        ),
        reference="https://zenodo.org/records/2603256",
        sources=[ZenodoSource(2603256)],
    ),
    Dataset(
        name="qg",
        description=(
            "Pythia 8 quark versus gluon jets from EnergyFlow: 2M particle-level jets in 20 npz files "
            "(`QG_jets_*.npz`, constituents as pt, y, phi, pdgid) plus 20 files that also hold b and c quark "
            "jets (`QG_jets_withbc_*.npz`). No detector simulation."
        ),
        reference="https://zenodo.org/records/3164691",
        sources=[ZenodoSource(3164691)],
    ),
    Dataset(
        name="jetclass",
        description=(
            "JetClass: 125M jets in 10 classes as ROOT files, in 12 tar archives (`train_100M` in 10 "
            "parts, `val_5M`, `test_20M`) that are unpacked after the download. Delphes, CMS card."
        ),
        reference="https://zenodo.org/records/6619768",
        sources=[ZenodoSource(6619768)],
        extract_archives=True,
    ),
    Dataset(
        name="jetclass2",
        description=(
            "JetClass-II: 188 jet classes as 2010 parquet files of 100k jets (`Res2P`, `Res34P`, `QCD`). The "
            "train/val/test split follows the file index. Delphes, CMS card."
        ),
        reference="https://huggingface.co/datasets/jet-universe/jetclass2",
        sources=[HuggingFaceSource("jet-universe/jetclass2", path="data")],
    ),
    Dataset(
        name="toptagxl",
        description=(
            "TopTagXL: 135M top versus QCD jets (100M train, 25M test, 10M val) with up to 128 constituents, "
            "charge, particle id flags and impact parameters. 13 tar archives that are unpacked "
            "after the download. Delphes 3.5.0, CMS card."
        ),
        reference="https://zenodo.org/records/10878355",
        sources=[ZenodoSource(10878355)],
        extract_archives=True,
    ),
    Dataset(
        name="atlas",
        description=(
            "ATLAS top tagging open data set: 42M train and 2.5M test jets as HDF5 (`train.h5` 139 GB, "
            "`test.h5` 8 GB) with calorimeter cluster kinematics, labels and event weights. ATLAS full simulation. "
            "Superseded by `atlas2`."
        ),
        reference="https://opendata.cern.ch/record/15013",
        sources=[CernOpenDataSource(15013)],
    ),
    Dataset(
        name="atlas2",
        description=(
            "ATLAS top tagging open data set with systematic uncertainties, the successor of `atlas`: 93M train and "
            "10M test jets (`--include nominal`, 100 GB) and 15 varied sets, as 2020 gzipped HDF5 files that are "
            "unpacked after the download. ATLAS full simulation."
        ),
        reference="https://opendata.cern.ch/record/80030",
        sources=[CernOpenDataSource(80030)],
        extract_archives=True,
    ),
    Dataset(
        name="jetset",
        description=(
            "ATLAS ttbar simulation for flavour tagging (JetSet): jets with tracks and truth hadrons in three "
            "HDF5 sizes, `small` 3 GB, `medium` 14 GB and `large` 91 GB. Pick one with `--include`. ATLAS full "
            "simulation."
        ),
        reference="https://opendata.cern.ch/record/93940",
        sources=[CernOpenDataSource(93940)],
    ),
    Dataset(
        name="jetset2",
        description=(
            "ATLAS simulation for flavour tagging (JetSet2), the successor of `jetset`: 11B jets from 7 processes "
            "with tracks, electrons, particle flow objects and truth hadrons, as 198 HDF5 files for training (50M "
            "jets, 72 GB each) and 111 for testing. Pick some with `--include`. ATLAS full simulation."
        ),
        reference="https://opendata.cern.ch/record/atlas-160006",
        sources=[CernOpenDataSource("atlas-160006")],
    ),
    Dataset(
        name="aspen",
        description=(
            "Aspen Open Jets: 178M AK8 jets with pT > 300 GeV from the CMS 2016 JetHT data (RunG and RunH) "
            "with up to 150 particle flow candidates per jet, 80 HDF5 files. Recorded CMS data."
        ),
        reference="https://www.fdr.uni-hamburg.de/record/16505",
        sources=[InvenioSource("https://www.fdr.uni-hamburg.de", 16505)],
    ),
    Dataset(
        name="hwresearch_delphes",
        description=(
            "HWresearch Delphes samples: Higgs (ggF, VBF, WH, ZH, ttH, tHq), top (ttbar, ttW, single top, three "
            "and four top, FCNC, stop) and photon processes at 13 TeV, about 10M events each, as Delphes ROOT "
            "event records (the `samples/` directory of the repository). Delphes 3.4.2, ATLAS-like card."
        ),
        reference="https://huggingface.co/datasets/HWresearch/Delphes",
        sources=[HuggingFaceSource("HWresearch/Delphes", path="samples")],
    ),
]

COLLECTION: dict[str, Dataset] = {dataset.name: dataset for dataset in _DATASETS}


def get_dataset(name: str) -> Dataset:
    if name not in COLLECTION:
        raise KeyError(f"Unknown dataset {name!r}. Known datasets: {', '.join(sorted(COLLECTION))}.")

    return COLLECTION[name]
