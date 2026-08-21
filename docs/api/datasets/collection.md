# Dataset Collection

::: seesawml.datasets.collection
    options:
        show_root_heading: true

The collection is the set of open datasets that `seesawml download-dataset` knows by name. Every entry points at the place the data was originally published (Zenodo, CERN Open Data, Hugging Face or the Uni Hamburg research data repository), so what you get is the raw release, in the format its authors chose, ready for our own preprocessing. Nothing is converted on the way.

```bash
seesawml download-dataset --list                                   # the entries below
seesawml download-dataset -d top qg -o /data/open_datasets         # one sub-directory per dataset
seesawml download-dataset -d atlas_flav -o /data/open_datasets --include small
seesawml download-dataset -d jetclass2 -o /data/open_datasets --include '^QCD_' --dry-run
```

`--include` is a regular expression on the path of a file inside the dataset, `--dry-run` lists the files with their sizes. An interrupted run resumes where it stopped, and a file that is already there with the right size is skipped. Tar archives (`jetclass`, `toptagxl`) are unpacked next to the archive and the archive is kept.

The **Detector** column says where the detector response comes from: a real experiment (recorded data or its full Geant4 simulation), a Delphes fast simulation with the named detector card, or none at all (particle level).

| Name | What | Detector | Size | Licence | Record | Paper |
|---|---|---|---|---|---|---|
| `top` | top versus QCD jets, 2M, the standard tagging benchmark | Delphes, ATLAS card | 1.7 GB | CC-BY-4.0 | [Zenodo 2603256](https://zenodo.org/records/2603256) | [arXiv:1902.09914](https://arxiv.org/abs/1902.09914) |
| `qg` | quark versus gluon jets, 2M, particle level | none | 4.3 GB | CC-BY-4.0 | [Zenodo 3164691](https://zenodo.org/records/3164691) | [arXiv:1810.05165](https://arxiv.org/abs/1810.05165) |
| `jetclass` | 10 jet classes, 125M jets | Delphes, CMS card | 190 GB | CC-BY-4.0 | [Zenodo 6619768](https://zenodo.org/records/6619768) | [arXiv:2202.03772](https://arxiv.org/abs/2202.03772) |
| `jetclass2` | 188 jet classes, 201M jets | Delphes, CMS card | 733 GB | MIT | [Hugging Face jet-universe/jetclass2](https://huggingface.co/datasets/jet-universe/jetclass2) | [arXiv:2405.12972](https://arxiv.org/abs/2405.12972) |
| `toptagxl` | top versus QCD jets, 135M, with charge, PID and impact parameters | Delphes 3.5.0, CMS card | 170 GB | CC-BY-4.0 | [Zenodo 10878355](https://zenodo.org/records/10878355) | none on the record |
| `atlas` | ATLAS top tagging, 44.5M jets with weights | ATLAS, full simulation | 147 GB | not stated | [CERN Open Data 15013](https://opendata.cern.ch/record/15013) | [arXiv:2407.20127](https://arxiv.org/abs/2407.20127) |
| `atlas_flav` | ATLAS flavour tagging (JetSet), jets with tracks | ATLAS, full simulation | 3 + 14 + 91 GB | CC0-1.0 | [CERN Open Data 93940](https://opendata.cern.ch/record/93940) | [arXiv:2505.19689](https://arxiv.org/abs/2505.19689) |
| `aspen` | Aspen Open Jets, 178M jets from CMS 2016 data | CMS, recorded data | 207 GB | CC-BY-4.0 | [ZFDM 16505](https://www.fdr.uni-hamburg.de/record/16505) | [arXiv:2412.10504](https://arxiv.org/abs/2412.10504) |
| `hwresearch_delphes` | Higgs, top and photon processes as full Delphes events | Delphes 3.4.2, ATLAS-like | 196 GB | not stated | [Hugging Face HWresearch/Delphes](https://huggingface.co/datasets/HWresearch/Delphes) | [arXiv:2412.10665](https://arxiv.org/abs/2412.10665) |

## `top`, Top Quark Tagging Reference Dataset

**What it is.** The benchmark every jet tagging architecture reports on: hadronically decaying top quarks (signal) against QCD dijets (background) at $\sqrt{s} = 14$ TeV, 2M jets split 1.2M train, 400k validation, 400k test with equal numbers of both classes. Jets are anti-$k_T$ with $R = 0.8$, $550 < p_T < 650$ GeV and $|\eta| < 2$. Top jets are matched to a parton-level top within $\Delta R = 0.8$ and to all its decay partons within $0.8$.

**Detector.** Pythia 8 showering, Delphes with the ATLAS detector card, no pile-up and no multi-parton interactions. The constituents are Delphes E-flow (particle flow) objects.

**Files and format.** `train.h5` (1.0 GB), `val.h5` (0.35 GB), `test.h5` (0.35 GB). Each is a pandas `HDFStore` with a single table called `table`, open it with `pandas.read_hdf(path, "table")`. Columns: `E_0, PX_0, PY_0, PZ_0` to `E_199, PX_199, PY_199, PZ_199` for the 200 leading constituents ($p_T$-ordered, zero-padded), the truth top four-momentum `truthE, truthPX, truthPY, truthPZ`, the split flag `ttv` (0 train, 1 test, 2 validation) and the label `is_signal_new` (1 top, 0 QCD).

**Links.** [Zenodo 2603256](https://zenodo.org/records/2603256), DOI 10.5281/zenodo.2603256. Paper: *The Machine Learning landscape of top taggers*, [arXiv:1902.09914](https://arxiv.org/abs/1902.09914), SciPost Phys. 7 (2019) 014.

## `qg`, Pythia8 Quark and Gluon Jets for Energy Flow

**What it is.** 2M jets for quark versus gluon discrimination, 1M of each, from $Z(\to \nu\nu)$ + jet production at $\sqrt{s} = 14$ TeV ($q\bar{q} \to Zg$ for gluon jets, $qg \to Zq$ for quark jets). Anti-$k_T$ $R = 0.4$ jets with $500 < p_T < 550$ GeV and $|y| < 1.7$.

**Detector.** None. The jets are built from the stable particles of Pythia 8.226, so the inputs are particle level with exact PDG identifiers.

**Files and format.** 20 files `QG_jets.npz`, `QG_jets_1.npz` to `QG_jets_19.npz` with 100k jets each, loaded with `numpy.load`. `X` has shape `(100000, max_particles, 4)` with `(pt, rapidity, phi, pdgid)` per particle, zero-padded, and `y` is the label, quark = 1 and gluon = 0. The 20 files `QG_jets_withbc_*.npz` are a second variant in which the quark class also contains $b$ and $c$ quark jets. The two variants are not meant to be mixed. The record holds both (4.3 GB), use `--include 'withbc'` or `--include '^QG_jets(_\d+)?\.npz$'` to take one.

**Links.** [Zenodo 3164691](https://zenodo.org/records/3164691), DOI 10.5281/zenodo.3164691. Paper: *Energy Flow Networks: Deep Sets for Particle Jets*, [arXiv:1810.05165](https://arxiv.org/abs/1810.05165), JHEP 01 (2019) 121. The Herwig 7.1 counterpart is [Zenodo 3066475](https://zenodo.org/records/3066475).

## `jetclass`, JetClass

**What it is.** 125M jets in 10 classes, 100M for training (10M per class), 5M for validation and 20M for testing: QCD (quarks and gluons), $H \to b\bar{b}$, $H \to c\bar{c}$, $H \to gg$, $H \to 4q$, $H \to \ell\nu qq'$, $Z \to qq$, $W \to qq$, $t \to bqq'$ and $t \to b\ell\nu$. Anti-$k_T$ $R = 0.8$ jets with $500 < p_T < 1000$ GeV and $|\eta| < 2$. The dataset behind the Particle Transformer and the usual choice for pre-training before fine-tuning on `top` or `qg`.

**Detector.** MadGraph5_aMC@NLO and Pythia 8 with Delphes using the CMS detector card. Constituents are Delphes particle flow candidates with impact parameters from the track smearing of that card.

**Files and format.** Twelve tar archives: `JetClass_Pythia_train_100M_part0.tar` to `part9.tar` (15 GB each), `JetClass_Pythia_val_5M.tar` (7.6 GB) and `JetClass_Pythia_test_20M.tar` (30 GB). They unpack into `train_100M/`, `val_5M/` and `test_20M/`, one ROOT file per class and 100k jets, for example `train_100M/HToBB_000.root`. Each file holds a `TTree` named `tree` with jagged per-particle branches `part_px, part_py, part_pz, part_energy, part_deta, part_dphi, part_d0val, part_d0err, part_dzval, part_dzerr, part_charge, part_isChargedHadron, part_isNeutralHadron, part_isPhoton, part_isElectron, part_isMuon`, jet branches `jet_pt, jet_eta, jet_phi, jet_energy, jet_nparticles, jet_sdmass, jet_tau1` to `jet_tau4`, one-hot labels `label_QCD, label_Hbb, label_Hcc, label_Hgg, label_H4q, label_Hqql, label_Zqq, label_Wqq, label_Tbqq, label_Tbl` and the truth particles `aux_genpart_*`. The files read directly with uproot and with the SeeSawML ROOT reader (tree key `tree`). Plan for 190 GB of archives plus the same again unpacked.

**Links.** [Zenodo 6619768](https://zenodo.org/records/6619768), DOI 10.5281/zenodo.6619768. Paper: *Particle Transformer for Jet Tagging*, [arXiv:2202.03772](https://arxiv.org/abs/2202.03772), ICML 2022.

## `jetclass2`, JetClass-II

**What it is.** The successor of JetClass with 188 fine-grained classes over a wide range of jet $p_T$ and mass, in three parts: `Res2P` (generic resonance $X \to$ 2 prongs, 30M jets), `Res34P` ($X \to$ 3 or 4 prongs, 129M jets) and `QCD` (42M jets). Every class records which partons and leptons started the jet, so the dataset supports tagging, regression and generation. The split follows the file index with a 4:1:1 ratio:

| Part | Train | Validation | Test |
|---|---|---|---|
| `Res2P` | `Res2P_0000` to `0199` | `0200` to `0249` | `0250` to `0299` |
| `Res34P` | `Res34P_0000` to `0859` | `0860` to `1074` | `1075` to `1289` |
| `QCD` | `QCD_0000` to `0279` | `0280` to `0349` | `0350` to `0419` |

**Detector.** Pythia 8 with Delphes and the CMS detector card, the same chain as JetClass.

**Files and format.** 2010 parquet files of 100k jets (about 350 MB each, 733 GB in total) in the `data/` directory of the repository, read with pyarrow or awkward. Columns: the JetClass `part_*` and `jet_*` branches plus the class index `jet_label` (0 to 187), the matched generator-level jet (`genpart_px` ... `genpart_pid` with production vertex `genpart_x, genpart_y, genpart_z, genpart_t`, and `genjet_pt, genjet_eta, genjet_phi, genjet_energy, genjet_sdmass, genjet_nparticles`) and the selected truth particles `aux_genpart_pt, aux_genpart_eta, aux_genpart_phi, aux_genpart_mass, aux_genpart_pid`. The full column table is on the [dataset card](https://huggingface.co/datasets/jet-universe/jetclass2). Use `--include` with the file ranges above to fetch one part or one split, for example `--include '^QCD_0(2[89]|3[0-4])\d\.parquet$'` for the QCD validation files.

**Links.** [Hugging Face jet-universe/jetclass2](https://huggingface.co/datasets/jet-universe/jetclass2), MIT licence. Paper: *Accelerating Resonance Searches via Signature-Oriented Pre-training*, [arXiv:2405.12972](https://arxiv.org/abs/2405.12972).

## `toptagxl`, TopTagXL

**What it is.** A large-scale version of `top`: 135M jets, 100M for training, 25M for testing and 10M for validation, half QCD jets from light hadrons and half hadronically decaying top quarks. The generation cuts are those of the reference dataset (parton-level cut at 400 GeV, hadronic top decays only) with an improved simulation: only fully reconstructed jets are kept ($\Delta R < 0.8$ between the jet and the parton-level top decay), $500 < p_T < 1000$ GeV, $|\eta| < 2$, anti-$k_T$ $R = 0.8$. Up to 128 constituents per jet with four-momenta, charge, a one-hot particle identification and track impact parameters, so the inputs match JetClass rather than the four-vectors-only `top`.

**Detector.** Pythia 8.310 and Delphes 3.5.0 with the CMS detector card, to which the smearing of the charged-track impact parameters (`trackResolutionCMS.tcl`) was added. The Pythia and Delphes cards are in `simulation_cards.zip`.

**Files and format.** Thirteen tar archives of 11 to 18 GB, 170 GB in total: `TopTagXL_train_part1.tar` to `part5.tar` hold QCD jets, `part6.tar` to `part10.tar` top jets, plus `TopTagXL_test_part1.tar`, `TopTagXL_test_part2.tar` and `TopTagXL_val.tar`. Each archive unpacks into ROOT files of about 110 to 140 MB (`qcd_000.root`, `top_000.root`, ...) in the weaver format, which is the JetClass layout: per-particle `part_px, part_py, part_pz, part_energy`, `part_charge` ($-1$, $0$, $1$), the flags `part_isChargedHadron, part_isNeutralHadron, part_isPhoton, part_isElectron, part_isMuon` and the displacement variables `part_D0, part_ErrD0, part_DZ, part_ErrDZ`. Use `--include 'val'` or `--include 'test'` to start small.

**Links.** [Zenodo 10878355](https://zenodo.org/records/10878355), DOI 10.5281/zenodo.10878355, by L. Favaro, T. Plehn and G. Kasieczka (August 2025), CC-BY-4.0. The record names no paper, it describes itself as the extension of the [Top Quark Tagging Reference Dataset](https://zenodo.org/records/2603256).

## `atlas`, ATLAS Top Tagging Open Data Set

**What it is.** The public ATLAS dataset for boosted top tagging: large-$R$ jets from ATLAS full simulation, 42M jets for training and 2.5M for testing, hadronic top quarks against QCD multijets. Each jet comes with its calorimeter constituents, the jet kinematics, a set of high-level substructure variables, the label and per-jet weights, so both weighted training and a physics-like evaluation are possible. The 2024 paper compares a range of taggers (high-level-variable networks, energy flow and particle flow networks, ResNet, ParticleNet, Particle Transformer) on exactly these files, which makes it the most realistic benchmark in the collection.

**Detector.** ATLAS, full Geant4 simulation of $\sqrt{s} = 13$ TeV collisions with pile-up.

**Files and format.** `train.h5` (139 GB) and `test.h5` (8 GB), plain HDF5 read with h5py. Constituent arrays `fjet_clus_pt, fjet_clus_eta, fjet_clus_phi, fjet_clus_E` with 200 entries per jet (MeV, zero-padded), jet kinematics `fjet_pt, fjet_eta, fjet_phi, fjet_m` (MeV), the substructure variables, `labels` (1 top, 0 QCD) and the weights. Both files are served over HTTPS from `opendata.cern.ch/eos/`, no XRootD needed.

**Links.** [CERN Open Data 15013](https://opendata.cern.ch/record/15013), DOI 10.7483/OPENDATA.ATLAS.FG5F.96GA, licence not stated on the record (ATLAS Open Data terms). Papers: *Accuracy versus precision in boosted top tagging with the ATLAS detector*, [arXiv:2407.20127](https://arxiv.org/abs/2407.20127), JINST 19 (2024) P08018, and the dataset note ATL-PHYS-PUB-2022-039. The same dataset with 17 systematic variations is [CERN Open Data 80030](https://opendata.cern.ch/record/80030), which uses file indices and is not in the collection yet.

## `atlas_flav`, ATLAS JetSet

**What it is.** 48.7M simulated $t\bar{t}$ events at $\sqrt{s} = 13.6$ TeV released for jet flavour tagging, the public counterpart of the samples behind the GN2 tagger. The HDF5 files hold structured arrays at event level, jet level (`jets`, with kinematics and the flavour label), track level (`tracks`, the tracks associated with each jet with their impact parameters) and for the truth hadrons (`truth_hadrons`). This is the dataset for the FTAG attention mode of the SeeSawML transformer.

**Detector.** ATLAS, full Geant4 simulation with Run 3 conditions.

**Files and format.** Three mutually exclusive files with the same structure: `mc-flavtag-ttbar-small.h5` (3.1 GB, 1.36M events, 5.6M jets), `mc-flavtag-ttbar-medium.h5` (13.9 GB, 6.23M events, 25.6M jets) and `mc-flavtag-ttbar-large.h5` (90.8 GB, 41.1M events, 168M jets). Together they are the complete dataset, the small one is meant for prototyping. Read with h5py, every dataset is a structured array whose field names are the variables. Start with `--include small`, drop the filter for everything.

**Links.** [CERN Open Data 93940](https://opendata.cern.ch/record/93940), DOI 10.7483/OPENDATA.ATLAS.QG8W.TO8P, CC0-1.0. Paper: *Transforming jet flavour tagging at ATLAS*, [arXiv:2505.19689](https://arxiv.org/abs/2505.19689), Nature Communications (2025), analysis FTAG-2023-05. ATLAS also publishes a reference training pipeline with the GN2 baselines: [gitlab.cern.ch/atlas/open-data/transforming-jet-flavor](https://gitlab.cern.ch/atlas/open-data/transforming-jet-flavor).

## `aspen`, Aspen Open Jets

**What it is.** 178M real jets from the CMS 2016 JetHT data streams (run periods G and H, CERN Open Data records 30508 and 30541), the largest open collider-data jet sample and the data part of the OmniLearned pre-training. Jets are AK8 (anti-$k_T$ $R = 0.8$) with $p_T > 300$ GeV, $|\eta| < 2.5$, tight jet identification and AK8-based trigger requirements, with up to 150 particle flow candidates per jet including impact parameters, charge, PDG id and PUPPI weight. There are no labels, the dataset is meant for unsupervised or self-supervised training and for anomaly detection.

**Detector.** CMS, recorded proton-proton collisions at $\sqrt{s} = 13$ TeV in 2016 (the 2016 UL MiniAOD release), processed with PFNano and the AOJProcessing scripts.

**Files and format.** 80 HDF5 files `RunG_batch0.h5` to `RunG_batch39.h5` and `RunH_batch0.h5` to `RunH_batch39.h5`, 2.3 to 5.3 GB each, 207 GB in total. Each file has four datasets: `jet_kinematics` (N, 4: pt, eta, phi, soft-drop mass), `PFCands` (N, 150, 11: px, py, pz, E, d0, d0 error, dz, dz error, charge, PDG id, PUPPI weight), `jet_tagging` (N, 13: number of constituents, $\tau_1$ to $\tau_4$, the ParticleNet tagging scores and the ParticleNet mass regression) and `event_info` (N, 3: run, luminosity block, event number). Use `--include RunG` for one run period.

**Links.** [Uni Hamburg ZFDM 16505](https://www.fdr.uni-hamburg.de/record/16505), DOI 10.25592/uhhfdm.16505, CC-BY-4.0. Paper: *Aspen Open Jets: Unlocking LHC Data for Foundation Models in Particle Physics*, [arXiv:2412.10504](https://arxiv.org/abs/2412.10504), Mach. Learn. Sci. Tech. 6 (2025) 030601. Processing code: [OzAmram/AOJProcessing](https://github.com/OzAmram/AOJProcessing).

## `hwresearch_delphes`, HWresearch Delphes samples

**What it is.** Full simulated events rather than single jets: Higgs production through gluon fusion, vector boson fusion, WH, ZH, $t\bar{t}H$ (including CP-odd variants) and $tHq$, top production through single top, $t\bar{t}$, $t\bar{t}W$, three-top, four-top, a flavour-changing neutral current $t\bar{t}$ sample and a stop-pair sample, and the photon processes $\gamma\gamma$ and $t\bar{t}\gamma\gamma$. About 10M events per process (5M for tHq and four-top), generated at NLO in QCD for the core samples. The collection entry takes the `samples/` directory of the repository, 46 ROOT files and 196 GB:

| Directory | Files | Size |
|---|---|---|
| `higgs/ggf`, `higgs/vbf`, `higgs/vh/wh`, `higgs/vh/zh` | LO and NLO, inclusive and truth-level variants, $1\ell$ and $2\ell$ selections for VH | 2.6 to 3.3 GB each, 0.0 to 0.6 GB for the selections |
| `higgs/top-associated/tth` | `ttH_NLO`, `_inc`, `_inc_truth`, `_had`, `_lep`, `_lep_loose`, `ttH_CPodd`, `_had`, `_lep_loose` | 4.2 to 8.8 GB each |
| `higgs/top-associated/thjb` | `tHjb_NLO`, `_inc`, `_inc_truth` | 2.5 to 2.6 GB each |
| `top/ttbar`, `top/ttv`, `top/single-top`, `top/multitop`, `top/fcnc`, `top/stop` | `ttbar`, `ttW`, `SingleT_schan`, `SingleT_tchan`, `ttt`, `tttt`, `FCNC_NLO_inc`, `STOP_LO_inc` | 1.9 to 7.9 GB each |
| `photon/yy`, `photon/ttyy` | `yy` (29 GB), `ttyy` (6 GB) | 35 GB |

The filename qualifiers are `LO`/`NLO` for the generation order, `inc` for inclusive decays, `truth` for files with truth-level information and `1l`, `2l`, `had`, `lep`, `loose`, `tight` for channel or selection variants. The canonical inventory with byte sizes is `metadata/samples.csv` in the repository.

**Detector.** MadGraph5_aMC@NLO 2.7.3, Pythia 8.235 (top and W decays with MadSpin) and Delphes 3.4.2 with an ATLAS-like detector configuration at $\sqrt{s} = 13$ TeV. Objects follow ATLAS-like selections: photons $p_T \geq 20$ GeV and $|\eta| \leq 2.37$, electrons $p_T \geq 10$ GeV and $|\eta| \leq 2.47$ (both excluding $1.37 < |\eta| < 1.52$), muons $p_T \geq 10$ GeV and $|\eta| \leq 2.7$, anti-$k_T$ $R = 0.4$ jets with $p_T \geq 25$ GeV and $|\eta| \leq 2.5$ with overlap removal against photons and leptons, $b$-jets by $\Delta R = 0.4$ matching to $b$ quarks with efficiency corrections that approximate ATLAS b-tagging.

**Files and format.** ROOT files with Delphes event records (the `Delphes` tree with `Jet`, `Electron`, `Muon`, `Photon`, `MissingET` and related branches), read with uproot or the SeeSawML ROOT reader. They land below `hwresearch_delphes/` as `higgs/...`, `top/...` and `photon/...`, without the `samples/` prefix of the repository. The authors note that trees and branches differ between production and analysis samples, so inspect each file before assuming a common schema. The repository also holds `analyses/` ($H \to WW$, $tH$ CP and $tH \to b\bar{b}$ ntuples, 5.5 GB), `derived/multilabel/` (51 GB) and `graphs/` (214 GB of pre-built graph tensors in `.bin` files); none of these is part of the collection entry. Use `--include 'tth/'` or `--include 'top/ttbar'` to fetch single processes.

**Links.** [Hugging Face HWresearch/Delphes](https://huggingface.co/datasets/HWresearch/Delphes), published August 2026, no licence stated on the dataset card. Paper: *Pretrained event classification model for high energy physics analysis*, [arXiv:2412.10665](https://arxiv.org/abs/2412.10665), JINST 21 (2026) P08006. The repository is a broader collection than the paper used, the authors ask not to infer which files entered the published results from directory names.
