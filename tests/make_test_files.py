#!/usr/bin/env python3
"""Take a fraction of events from each ROOT file and save to output directory."""

import argparse
import os

import ROOT


def skim_file(inpath: str, outpath: str, fraction: float) -> None:
    fin = ROOT.TFile.Open(inpath)
    fout = ROOT.TFile.Open(outpath, "RECREATE")

    for dirkey in fin.GetListOfKeys():
        topdir = dirkey.ReadObj()
        if not isinstance(topdir, ROOT.TDirectoryFile):
            continue

        out_topdir = fout.mkdir(topdir.GetName(), topdir.GetTitle())
        out_topdir.cd()

        seen: set[str] = set()
        for subkey in topdir.GetListOfKeys():
            name = subkey.GetName()
            if name in seen:
                continue
            seen.add(name)
            subobj = subkey.ReadObj()

            # TTree: copy first N% of entries
            if isinstance(subobj, ROOT.TTree):
                n_entries = subobj.GetEntries()
                n_copy = max(1, int(n_entries * fraction))
                print(f"  Tree '{subobj.GetName()}': {n_entries} -> {n_copy} entries")
                out_topdir.cd()
                new_tree = subobj.CloneTree(0)
                for i in range(n_copy):
                    subobj.GetEntry(i)
                    new_tree.Fill()
                new_tree.Write()

            # Subdirectory (cutflow, hist, metadata): copy fully
            elif isinstance(subobj, ROOT.TDirectoryFile):
                out_subdir = out_topdir.mkdir(subobj.GetName(), subobj.GetTitle())
                out_subdir.cd()
                for contentkey in subobj.GetListOfKeys():
                    content = contentkey.ReadObj()
                    content.Write()
                out_topdir.cd()

            # Anything else: copy as-is
            else:
                out_topdir.cd()
                subobj.Write()

    fout.Close()
    fin.Close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Skim a fraction of events from ROOT files. "
        "This is used to create small test files for unit testing. "
        "Use with setupATLAS in a container and an LCG release that has ROOT installed."
    )
    parser.add_argument(
        "-i",
        "--input-dir",
        required=True,
        help="Input directory containing ROOT files",
    )
    default_output = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    parser.add_argument(
        "-o",
        "--output-dir",
        default=default_output,
        help=f"Output directory for skimmed files (default: {default_output})",
    )
    parser.add_argument(
        "-f",
        "--fraction",
        type=float,
        default=0.01,
        help="Fraction of events to keep (default: 0.01 = 1%)",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    for fname in sorted(os.listdir(args.input_dir)):
        if not fname.endswith(".root"):
            continue

        inpath = os.path.join(args.input_dir, fname)
        outpath = os.path.join(args.output_dir, fname)

        print(f"Processing {fname} ...")
        skim_file(inpath, outpath, args.fraction)
        print(f"  -> Saved to {outpath}")

    print("Done!")


if __name__ == "__main__":
    main()
