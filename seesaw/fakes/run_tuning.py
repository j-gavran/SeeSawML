import argparse
import os
import time
from multiprocessing import Process


def run(n) -> None:
    time.sleep(n)
    os.system("python seesaw/fakes/fakes_trainer.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_jobs", type=int, default=1, help="Number of parallel jobs.")

    args = parser.parse_args()
    n_jobs = args.n_jobs

    for n in range(n_jobs):
        p = Process(target=run, args=(n,))
        p.start()

    p.join()
