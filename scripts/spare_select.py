"""Write the archive member paths of the SPARE projections acquired in given respiratory bins.

Reads <root>/**/Proj/RespBin.csv (extracted beforehand) and prints, for each scan, the
Proj_XXXXX.bin (1-indexed, one line of RespBin.csv per projection) whose bin is in --bins.

    python scripts/spare_select.py data/SPARE/extracted --bins 1 6 > names.txt
"""

import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("--bins", nargs="+", type=int, default=[1, 6])
    args = p.parse_args()
    for csv in sorted(args.root.rglob("Proj/RespBin.csv")):
        bins = [int(float(x)) for x in csv.read_text().split()]
        rel = csv.parent.relative_to(args.root)
        for k, b in enumerate(bins, start=1):
            if b in args.bins:
                print(f"{rel.as_posix()}/Proj_{k:05d}.bin")


if __name__ == "__main__":
    main()
