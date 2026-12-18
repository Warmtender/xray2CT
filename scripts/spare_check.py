"""Check the SPARE projection geometry: render a volume along the rays of real projections and
compare to the measured images, for every convention we are unsure of (detector flips, origin).

The right convention gives a clearly higher NCC (the volume may come from another day: the prior
CT, so only the ranking matters). Writes a figure of measured vs rendered images.

    python scripts/spare_check.py data/SPARE/extracted/MonteCarloDatasets/Validation/P1/MC_V_P1_NS_01 \
        data/SPARE/extracted/MonteCarloDatasets/Validation/P1/MC_V_P1_Prior/CT_06.mha --bin 6
"""

import argparse
import itertools
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from diffdrr.drr import DRR

sys.path.insert(0, str(Path(__file__).parent))
from prepare_totalseg import output_grid, resample  # noqa: E402

from xray2ct.data import load_processed  # noqa: E402
from xray2ct.rtk import RayProjector  # noqa: E402
from xray2ct.similarity import ncc  # noqa: E402
from xray2ct.spare import Scan, read_mha_ras  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scan", type=Path)
    p.add_argument("volume", type=Path, help="MHA volume in HU (prior CT) or attenuation (--mu)")
    p.add_argument("--mu", action="store_true", help="volume holds attenuation, not HU")
    p.add_argument("--center-on", type=Path, help="mask MHA: move its centroid to the isocenter "
                   "(clinical priors are not in the treatment frame; the plan isocenter sits on the target)")
    p.add_argument("--bin", type=int, default=6)
    p.add_argument("--n-views", type=int, default=4)
    p.add_argument("--size", type=int, default=112)
    p.add_argument("--spacing", type=float, default=4.0)
    p.add_argument("--bin-factor", type=int, default=0, help="0: per detector")
    p.add_argument("--out", type=Path, default=Path("runs/spare_check.png"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    scan = Scan(args.scan)
    args.bin_factor = args.bin_factor or scan.det["bin_factor"]
    arr, aff = read_mha_ras(args.volume)
    arr = arr.astype(np.float32)
    if args.center_on:
        m, maff = read_mha_ras(args.center_on)
        c = (maff @ np.append(np.argwhere(m > 0).mean(0), 1))[:3]
        aff = aff.copy()
        aff[:3, 3] -= c
        print(f"target centroid {c.round(1)} mm moved to the isocenter")
    if args.mu:  # attenuation -> HU with water = median of the soft-tissue range
        body = arr[arr > 0.5 * np.percentile(arr, 99)]
        arr = 1000 * (arr / np.median(body) - 1)
    print(f"volume {arr.shape}, values {np.percentile(arr, [1, 50, 99])}, affine diag {np.diag(aff)[:3]}")
    dst = output_grid((0.0, 0.0, 0.0), args.size, args.spacing)  # centered on the isocenter
    src_sp = np.linalg.norm(aff[:3, :3], axis=0)
    ct = resample(arr, aff, dst, args.size, order=1, cval=-1000, sigma=np.maximum(args.spacing / src_sp - 1, 0) / 2)
    with tempfile.TemporaryDirectory() as tmp:
        tpl = Path(tmp) / "t.pt"
        torch.save({"ct": torch.from_numpy(np.round(ct).astype(np.int16)), "labels": torch.zeros(ct.shape, dtype=torch.uint8),
                    "fov": torch.ones(ct.shape, dtype=torch.bool), "affine": torch.from_numpy(dst), "id": "check"}, tpl)
        subject = load_processed(tpl)
    drr = DRR(subject, sdd=1500.0, height=8, delx=1.0).to(args.device)
    mu = drr.density[None].to(args.device)

    ks = np.nonzero(scan.bins == args.bin)[0]
    ks = ks[np.linspace(0, len(ks) - 1, args.n_views).round().astype(int)]
    print(f"projections {ks.tolist()} at {scan.angles[ks].round(1).tolist()} deg")
    nu, sp = scan.det["nu"], scan.det["spacing"]
    half = (nu - 1) / 2 * sp
    origins = {"centered": None, "first at offset": (-half + 148.0, -(scan.det["nv"] - 1) / 2 * sp),
               "first at -offset": (-half - 148.0, -(scan.det["nv"] - 1) / 2 * sp)}
    results = []
    for (oname, origin), fu, fv in itertools.product(origins.items(), (False, True), (False, True)):
        views, imgs = zip(*(scan.view(int(k), args.bin_factor, fu, fv, origin) for k in ks))
        proj = RayProjector(drr, torch.linalg.inv(torch.from_numpy(dst)), list(views)).to(args.device)
        with torch.no_grad():
            sim = proj(mu)[0]
        real = torch.stack(imgs).to(args.device)
        scores = [ncc(sim[i][None], real[i][None]).item() for i in range(len(ks))]
        results.append((np.mean(scores), oname, fu, fv, scores, sim.cpu(), real.cpu()))
        print(f"origin {oname:17s} flip_u {fu!s:5s} flip_v {fv!s:5s}  NCC mean {np.mean(scores):.3f}  per view "
              + " ".join(f"{s:.3f}" for s in scores), flush=True)
    best = max(results, key=lambda r: r[0])
    print(f"best: origin {best[1]}, flip_u {best[2]}, flip_v {best[3]}, NCC {best[0]:.3f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _, _, _, _, scores, sim, real = best
    fig, ax = plt.subplots(2, len(ks), figsize=(3.2 * len(ks), 5))
    for i in range(len(ks)):
        ax[0, i].imshow(real[i], cmap="gray")
        ax[0, i].set_title(f"measured {scan.angles[ks[i]]:.0f} deg")
        ax[1, i].imshow(sim[i], cmap="gray")
        ax[1, i].set_title(f"rendered, NCC {scores[i]:.2f}")
    for a in ax.flat:
        a.axis("off")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, dpi=80)
    print(f"figure: {args.out}")


if __name__ == "__main__":
    main()
