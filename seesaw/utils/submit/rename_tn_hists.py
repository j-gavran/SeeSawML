import argparse
import glob
import logging
import os

logging.basicConfig(level=logging.INFO)

if __name__ == "__main__":
    # example: python3 seesaw/utils/submit/rename_tn_hists.py -p /eos/user/e/esanzani/analysisLRSM/ntuples/preselectionML
    parser = argparse.ArgumentParser(description="Rename root files to have unique names.")
    parser.add_argument(
        "-p",
        "--eos_path",
        required=True,
        type=str,
        help="Path to the ML preselection folder.",
    )
    args = parser.parse_args()

    all_files = glob.glob(os.path.join(args.eos_path, "**", "*.root"), recursive=True)

    logging.info(f"Found {len(all_files)} files to rename.")

    for old_name in all_files:
        split_file = old_name.split("/")
        job_name = split_file[-2]
        new_name = os.path.join("/".join(split_file[:-1]), f"{job_name}.root")

        os.rename(old_name, new_name)
