"""Table 3: stamp-size, FFT-size and batch-size bins of the four full-scene timing runs.

The bins of each run are read from the runs themselves: a run folder
`{image_slen}-{n_samples}-...-hb{h}-...-{outliers|no-outliers}` names its bin hash `h`,
and `bin_hash.json` (written by `bin/timing_tests_general.py`) maps each bin string
`stamps-Ms-ffts` to its hash.

For each bin the table also gives the share of catalog galaxies drawn in it and the
mean number per scene. These repeat the catalog cuts of `bin/timing_tests_general.py`
(keep `good_size + BUFFER <= image size`; without outliers, also keep
`good_size < quantile(1 - OUTLIER_FRACTION)`) and its bin assignment (smallest bin with
`good_size + BUFFER <= stamp`, as in `prepare_per_bin_samples`), using the GalSim good
sizes of the reference PSF (Moffat, FWHM 1.0, the largest PSF of the runs). The mean
number of galaxies per scene is the Poisson mean of `get_one_full_sample`.
"""

import json
from pathlib import Path

import numpy as np
import typer

# ---------------------------------------------------------------- parameters
REPO = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO / "output" / "timing_results"
CACHE_FILE = REPO / "output" / "cache" / "good_sizes-moffat-fwhm1-beta2.5-imag27-hlr0.npz"
IMAGE_SIZES = (250, 1000)  # pixels
OUTLIER_LABELS = {"outliers": "Yes", "no-outliers": "No"}  # folder suffix -> table entry
PIXEL_SCALE = 0.2  # arcsec
CATALOG_SIDE = 3600.0  # arcsec (one square degree)
# as in sbatch/gpu-master.sbatch and bin/timing_tests_general.py (not in the bin hash)
BUFFER = 4  # pixels
OUTLIER_FRACTION = 1e-2
MAX_N_ITERS = 5
# ----------------------------------------------------------------------------


def find_run(results_dir: Path, image_slen: int, suffix: str) -> Path:
    matches = [
        p
        for p in results_dir.glob(f"{image_slen}-*-{suffix}")
        # "-outliers" also matches "-no-outliers"
        if p.is_dir() and (suffix == "no-outliers" or not p.name.endswith("-no-outliers"))
    ]
    assert len(matches) == 1, f"Expected one run for {image_slen}, {suffix}: {matches}"
    return matches[0]


def run_bins(run_dir: Path, hashes: dict) -> tuple[list[int], list[int], list[int]]:
    """(stamps, Ms, ffts) of a run, from the hash in its folder name."""
    (h,) = [p[2:] for p in run_dir.name.split("-") if p.startswith("hb")]
    (key,) = [k for k, v in hashes.items() if v == int(h)]
    vals = [int(x) for x in key.split("-")]
    n = len(vals) // 3
    assert 3 * n == len(vals), key
    return vals[:n], vals[n : 2 * n], vals[2 * n :]


def catalog_good_sizes(good_sizes: np.ndarray, image_slen: int, outliers: bool):
    """Good sizes of the catalog galaxies a run samples from (its catalog cuts)."""
    g = good_sizes[good_sizes + BUFFER <= image_slen]
    if not outliers:
        g = g[g < np.quantile(g, 1 - OUTLIER_FRACTION)]
    return g


def bin_rows(image_slen, label, stamps, ms, ffts, g):
    mean_n = len(g) / CATALOG_SIDE**2 * (image_slen * PIXEL_SCALE) ** 2
    rows, lo = [], -np.inf
    for ii, (s, m, f) in enumerate(zip(stamps, ms, ffts)):
        in_bin = (g + BUFFER > lo) & (g + BUFFER <= s)
        share = in_bin.mean()
        lo = s
        first = ii == 0
        cells = [
            str(image_slen) if first else "",
            label if first else "",
            str(s),
            str(f),
            str(m),
            f"{100 * share:.1f}" if share >= 1e-3 else f"{100 * share:.2f}",
            f"{share * mean_n:.0f}" if share * mean_n >= 10 else f"{share * mean_n:.1f}",
        ]
        rows.append(" & ".join(cells) + " \\\\")
        print(
            f"  stamp {s:5d} fft {f:5d} M {m:5d}  share {100 * share:6.2f}%  "
            f"mean/scene {share * mean_n:8.2f}  capacity {m * MAX_N_ITERS}"
        )
    assert lo >= g.max() + BUFFER, "some galaxies are in no bin"
    return rows, mean_n


def make_table(blocks: list[list[str]]) -> str:
    body = []
    for ii, rows in enumerate(blocks):
        if ii > 0:
            body.append("\\midrule")
        body += rows
    lines = [
        "% Table 3: size bins of the full-scene timing runs. Written by jax-galsim-code-paper-scripts",
        "% paper/table3_bins.py; do not edit by hand. Use with \\input{tables/table3_bins.txt}.",
        "\\begin{table}",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\caption{Size bins for the full-scene benchmarks}",
        "\\label{tab:bins}",
        "\\begin{tabular}{llrrrrr}",
        "\\toprule",
        "Image & Outliers & Stamp & FFT & $M$ & Share (\\%) & Per scene \\\\",
        "\\midrule",
        *body,
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\smallskip",
        "\\parbox{\\columnwidth}{\\emph{Note.} `Image' is the side length of the square"
        " scene. Each row is one size bin, drawn by its own jitted function with a fixed"
        " stamp size and FFT size (all sizes in pixels). A galaxy is"
        f" drawn in the smallest bin whose stamp is at least its \\galsim good size plus {BUFFER}"
        " pixels. Each bin draws batches of $M$ galaxies, padded with zero-flux galaxies,"
        f" with at most {MAX_N_ITERS} batches per scene. `Share' is the percentage of the"
        " catalog galaxies (after the cuts of each run) that fall in the bin, and"
        " `Per scene' the mean number of them in a scene.}",
        "\\end{table}",
    ]
    return "\n".join(lines) + "\n"


def main(
    out: Path = typer.Option(..., help="Output .txt path (LaTeX)."),
    results_dir: Path = typer.Option(RESULTS_DIR, help="Folder with the timing runs."),
    cache_file: Path = typer.Option(CACHE_FILE, help="GalSim good sizes (reference PSF)."),
):
    hashes = json.loads((results_dir / "bin_hash.json").read_text())
    good_sizes = np.load(cache_file)["good_sizes"]
    blocks = []
    for image_slen in IMAGE_SIZES:
        for suffix, label in OUTLIER_LABELS.items():
            run_dir = find_run(results_dir, image_slen, suffix)
            stamps, ms, ffts = run_bins(run_dir, hashes)
            g = catalog_good_sizes(good_sizes, image_slen, outliers=suffix == "outliers")
            print(f"{run_dir.name}")
            rows, mean_n = bin_rows(image_slen, label, stamps, ms, ffts, g)
            print(f"  mean galaxies per scene {mean_n:.1f}")
            blocks.append(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(make_table(blocks))
    print(f"Saved {out}")


if __name__ == "__main__":
    typer.run(main)
