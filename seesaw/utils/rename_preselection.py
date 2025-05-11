import argparse
import glob
import logging
import os

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def main():
    parser = argparse.ArgumentParser(description="Rename root files from TN preselection to have unique names.")
    parser.add_argument(
        "-p",
        "--path",
        required=True,
        type=str,
        help="Path to the preselection folder.",
    )
    args = parser.parse_args()

    all_files = glob.glob(os.path.join(args.path, "**", "*.root"), recursive=True)

    logging.info(f"Found {len(all_files)} files to rename in {args.path}.")

    for old_name in all_files:
        split_file = old_name.split("/")
        job_name = split_file[-2]
        new_name = os.path.join("/".join(split_file[:-1]), f"{job_name}.root")

        if old_name == new_name:
            logging.info(f"File {old_name} already has the correct name.")
            continue

        os.rename(old_name, new_name)

    logging.info("Done renaming files.")


if __name__ == "__main__":
    main()
