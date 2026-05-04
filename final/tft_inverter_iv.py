from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = BASE_DIR / "iv"
DEFAULT_OUTPUT_PATH = BASE_DIR / "iv_curves.png"


def _parse_b1500_csv(csv_path: Path) -> dict[str, np.ndarray]:
    header: list[str] | None = None
    rows: list[list[float]] = []

    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if not row:
                continue
            record_type = row[0].strip()
            if record_type == "DataName":
                header = [item.strip() for item in row[1:]]
                continue
            if record_type != "DataValue" or header is None:
                continue

            values_raw = row[1 : 1 + len(header)]
            if len(values_raw) != len(header):
                continue

            try:
                rows.append([float(item) for item in values_raw])
            except ValueError:
                continue

    if header is None:
        raise ValueError(f"No DataName section found in {csv_path}")
    if not rows:
        raise ValueError(f"No DataValue rows found in {csv_path}")

    data_matrix = np.asarray(rows, dtype=float)
    return {name: data_matrix[:, idx] for idx, name in enumerate(header)}


def _dataset_label(path: Path) -> str:
    return path.stem.split("[", maxsplit=1)[0].strip()


def _split_bidirectional_sweep(x: np.ndarray, y: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    if x.size < 2 or x.size != y.size:
        return [(x, y)]

    diffs = np.diff(x)
    nonzero = diffs[np.abs(diffs) > 1e-12]
    if nonzero.size == 0:
        return [(x, y)]

    segments: list[tuple[int, int]] = []
    start = 0
    current_direction = np.sign(nonzero[0])

    for idx, delta in enumerate(diffs, start=1):
        if np.abs(delta) <= 1e-12:
            continue
        direction = np.sign(delta)
        if direction != current_direction:
            segments.append((start, idx))
            start = idx
            current_direction = direction

    segments.append((start, x.size))

    return [(x[a:b], y[a:b]) for a, b in segments if (b - a) >= 2]


def plot_iv_curves(data_dir: Path, output_path: Path, show: bool) -> Path:
    csv_paths = sorted(data_dir.rglob("*.csv"))
    if not csv_paths:
        raise ValueError(f"No CSV files found under {data_dir}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    ax_id_vg, ax_vout_vin = axes

    tft_count = 0
    inverter_transfer_count = 0

    for csv_path in csv_paths:
        data = _parse_b1500_csv(csv_path)
        label = _dataset_label(csv_path)

        if {"Vg", "Id"}.issubset(data):
            ax_id_vg.semilogy(
                data["Vg"], np.abs(data["Id"]), linewidth=1.4, label=label
            )
            tft_count += 1

        if {"VIN", "VOUT"}.issubset(data):
            sweep_segments = _split_bidirectional_sweep(data["VIN"], data["VOUT"])
            if len(sweep_segments) == 1:
                ax_vout_vin.plot(
                    data["VIN"], data["VOUT"], linewidth=1.4, label=f"{label} (single)"
                )
                inverter_transfer_count += 1
            else:
                for segment_idx, (vin_seg, vout_seg) in enumerate(sweep_segments):
                    direction_tag = "up" if vin_seg[-1] >= vin_seg[0] else "down"
                    ax_vout_vin.plot(
                        vin_seg,
                        vout_seg,
                        linewidth=1.4,
                        label=f"{label} ({direction_tag} {segment_idx + 1})",
                    )
                    inverter_transfer_count += 1

    if tft_count == 0 and inverter_transfer_count == 0:
        raise ValueError("No recognizable IV datasets found.")

    ax_id_vg.set_title("TFT Transfer (Id vs Vg)")
    ax_id_vg.set_xlabel("Vg (V)")
    ax_id_vg.set_ylabel("|Id| (A)")
    ax_id_vg.grid(True, alpha=0.25)

    ax_vout_vin.set_title("Inverter Transfer (Vout vs Vin)")
    ax_vout_vin.set_xlabel("Vin (V)")
    ax_vout_vin.set_ylabel("Vout (V)")
    ax_vout_vin.set_xlim(0.0, 1.0)
    ax_vout_vin.grid(True, alpha=0.25)

    for axis in axes:
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            axis.legend(loc="best", fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)

    if show:
        plt.show()
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot TFT and inverter IV curves from B1500A CSV exports."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Folder containing CSV files (searched recursively).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output image path.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the plot window after saving.",
    )
    args = parser.parse_args()

    saved = plot_iv_curves(args.data_dir, args.out, args.show)
    print(f"Saved plot: {saved}")


if __name__ == "__main__":
    main()
