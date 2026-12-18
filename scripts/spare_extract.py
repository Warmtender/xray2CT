"""List or extract parts of the SPARE multi-volume 7z archives (no 7-Zip binary needed).

The password is the one published in the SPARE instructions (Instructions_Datasets.pdf, section 2).

    uv run --with py7zr --with multivolumefile python scripts/spare_extract.py list \
        data/SPARE/SPARE_PublicArchive/ParticipantDatasets/MonteCarloDatasets.7z
    uv run --with py7zr --with multivolumefile python scripts/spare_extract.py extract \
        data/SPARE/SPARE_PublicArchive/ParticipantDatasets/MonteCarloDatasets.7z data/SPARE/extracted \
        --include '*_Prior/*' '*/Proj/*' --exclude '*Proj_Full*'
"""

import argparse
import fnmatch
import time

import multivolumefile
import py7zr

PASSWORD = "#MakeIt1Minute!"


def open_archive(base):
    """base: path without the .001 suffix, e.g. .../MonteCarloDatasets.7z"""
    vol = multivolumefile.MultiVolume(base, mode="rb", ext_digits=3)  # base.001, base.002, ...
    return vol, py7zr.SevenZipFile(vol, mode="r", password=PASSWORD)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["list", "extract"])
    p.add_argument("archive", help="path without the .001 suffix")
    p.add_argument("out", nargs="?", default=None)
    p.add_argument("--include", nargs="*", default=["*"], help="fnmatch patterns on the member path")
    p.add_argument("--exclude", nargs="*", default=[])
    p.add_argument("--names-from", help="file with exact member paths, one per line (added to --include matches)")
    args = p.parse_args()

    vol, z = open_archive(args.archive)
    infos = z.list()
    if args.action == "list":
        dirs = {}
        for i in infos:
            top = "/".join(i.filename.split("/")[:4])
            n, s = dirs.get(top, (0, 0))
            dirs[top] = (n + (not i.is_directory), s + (i.uncompressed or 0))
        for d, (n, s) in sorted(dirs.items()):
            print(f"{s / 1e9:8.2f} GB {n:6d} files  {d}")
        print(f"total {sum(s for _, s in dirs.values()) / 1e9:.1f} GB, {len(infos)} entries")
        return
    names = set(open(args.names_from).read().split()) if args.names_from else set()
    include = args.include if args.include != ["*"] or not names else []
    keep = [i.filename for i in infos if not i.is_directory
            and (i.filename in names or any(fnmatch.fnmatch(i.filename, pat) for pat in include))
            and not any(fnmatch.fnmatch(i.filename, pat) for pat in args.exclude)]
    size = sum(i.uncompressed or 0 for i in infos if i.filename in set(keep))
    print(f"extracting {len(keep)} files, {size / 1e9:.1f} GB -> {args.out}", flush=True)
    t0 = time.time()
    z.extract(path=args.out, targets=keep)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)
    z.close()
    vol.close()


if __name__ == "__main__":
    main()
