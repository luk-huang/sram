from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = BASE_DIR / "sram_iv"
DEFAULT_OUTPUT_PATH = BASE_DIR / "sram_iv_overview.png"
DEFAULT_WRITE_READ_OUTPUT_PATH = BASE_DIR / "sram_iv_write_read_subplots.png"


def _clean_label(raw: str) -> str:
    trimmed = raw.strip()
    trimmed = re.sub(r"\(\d+\)\s*$", "", trimmed)
    return trimmed or "unnamed"


def _parse_b1500_csv(csv_path: Path) -> tuple[str, list[str], np.ndarray]:
    setup_title: str | None = None
    header: list[str] | None = None
    rows: list[list[float]] = []
    plain_table_mode = False

    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if not row:
                continue
            record_type = row[0].strip()
            record_type_lower = record_type.lower()

            if record_type_lower in {"setuptitle", "setup title"} and len(row) > 1:
                setup_title = row[1].strip()
                continue

            if record_type == "DataName":
                header = [item.strip() for item in row[1:]]
                plain_table_mode = False
                continue

            if record_type == "DataValue" and header is not None:
                values_raw = row[1 : 1 + len(header)]
                if len(values_raw) != len(header):
                    continue

                try:
                    rows.append([float(item) for item in values_raw])
                except ValueError:
                    continue
                continue

            if header is None:
                possible_header = [item.strip() for item in row]
                if len(possible_header) < 2:
                    continue
                if all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", item) for item in possible_header):
                    header = possible_header
                    plain_table_mode = True
                    continue

            if not plain_table_mode or header is None:
                continue

            values_raw = [item.strip() for item in row[: len(header)]]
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

    data = np.asarray(rows, dtype=float)
    label = _clean_label(setup_title or csv_path.stem.split("[", maxsplit=1)[0])
    return label, header, data


def _select_x_index(columns: list[str]) -> int:
    for idx, name in enumerate(columns):
        lowered = name.lower()
        if lowered.startswith("v") or lowered in {"vin", "vg", "vout"}:
            return idx
    return 0


def _select_y_index(columns: list[str], x_idx: int) -> int:
    for idx, name in enumerate(columns):
        if idx == x_idx:
            continue
        if name.lower().startswith("i"):
            return idx

    for idx in range(len(columns)):
        if idx != x_idx:
            return idx
    raise ValueError("No y column available.")


def _dataset_trace_label(csv_path: Path) -> str:
    stem = csv_path.stem
    if "[" in stem:
        stem = stem.split("[", maxsplit=1)[1]
    stem = stem.strip(" ]")
    return stem or csv_path.stem


def plot_sram_iv(data_dir: Path, output_path: Path, show: bool) -> Path:
    csv_paths = sorted(data_dir.rglob("*.csv"))
    if not csv_paths:
        raise ValueError(f"No CSV files found under {data_dir}")

    grouped: dict[str, list[tuple[Path, list[str], np.ndarray]]] = {}
    for csv_path in csv_paths:
        setup_title, columns, data = _parse_b1500_csv(csv_path)
        grouped.setdefault(setup_title, []).append((csv_path, columns, data))

    group_names = sorted(grouped.keys())
    n_plots = len(group_names)
    n_cols = 2
    n_rows = math.ceil(n_plots / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13, 4.2 * n_rows))
    axes_array = np.atleast_1d(axes).ravel()

    for ax, group_name in zip(axes_array, group_names):
        series = grouped[group_name]
        used_log_scale = False
        y_label_name: str | None = None

        for csv_path, columns, data in series:
            x_idx = _select_x_index(columns)
            y_idx = _select_y_index(columns, x_idx)

            x = data[:, x_idx]
            y = data[:, y_idx]

            y_name = columns[y_idx]
            if y_name.lower().startswith("i"):
                y = np.abs(y)
                used_log_scale = True
                if y_label_name is None:
                    y_label_name = f"|{y_name}|"
            else:
                y_label_name = y_name

            ax.plot(x, y, linewidth=1.2, label=_dataset_trace_label(csv_path))

        if used_log_scale:
            ax.set_yscale("log")
            if y_label_name is None:
                y_label_name = "abs(current)"
        elif y_label_name is None:
            y_label_name = "value"

        x_label_name = series[0][1][_select_x_index(series[0][1])]
        ax.set_title(group_name)
        ax.set_xlabel(x_label_name)
        ax.set_ylabel(y_label_name)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7, loc="best")

    for idx in range(n_plots, len(axes_array)):
        fig.delaxes(axes_array[idx])

    fig.suptitle("SRAM IV Data Overview", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    if show:
        plt.show()
    plt.close(fig)
    return output_path


def plot_write_read_subplots(
    data_dir: Path, output_path: Path, show: bool
) -> tuple[Path, int]:
    csv_paths = sorted(data_dir.rglob("*.csv"))
    datasets: list[tuple[Path, str, list[str], np.ndarray]] = []

    for csv_path in csv_paths:
        setup_title, columns, data = _parse_b1500_csv(csv_path)
        setup_key = setup_title.lower()
        if not setup_key.startswith("sram-write-read"):
            continue
        datasets.append((csv_path, setup_title, columns, data))

    if not datasets:
        raise ValueError("No SRAM-write-read or SRAM-write-read-BLB datasets found.")

    n_plots = len(datasets)
    n_cols = 3
    n_rows = math.ceil(n_plots / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3.6 * n_rows))
    axes_array = np.atleast_1d(axes).ravel()

    for ax, (csv_path, setup_title, columns, data) in zip(axes_array, datasets):
        x = np.arange(data.shape[0], dtype=float)
        x_name = "Sample index (time order)"

        current_indices = [
            idx
            for idx, name in enumerate(columns)
            if name.lower().startswith("i")
        ]
        y_indices = current_indices or list(range(len(columns)))

        for y_idx in y_indices:
            y = data[:, y_idx]
            y_name = columns[y_idx]
            if y_name.lower().startswith("i"):
                y = np.abs(y)
            ax.plot(x, y, linewidth=1.0, label=y_name)

        if current_indices:
            ax.set_yscale("log")
            ax.set_ylabel("|I| (A)")
        else:
            ax.set_ylabel("Value")

        ax.set_title(f"{setup_title}: {_dataset_trace_label(csv_path)}", fontsize=8)
        ax.set_xlabel(x_name)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=6)

    for idx in range(n_plots, len(axes_array)):
        fig.delaxes(axes_array[idx])

    fig.suptitle("SRAM Write-Read and Write-Read-BLB (one chart per run)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    if show:
        plt.show()
    plt.close(fig)
    return output_path, n_plots


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot grouped overview traces from final/sram_iv B1500A exports."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Folder containing SRAM IV CSV files (searched recursively).",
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
        help="Display plot window after saving.",
    )
    parser.add_argument(
        "--write-read-out",
        type=Path,
        default=DEFAULT_WRITE_READ_OUTPUT_PATH,
        help="Output image path for write-read/write-read-BLB subplots.",
    )
    args = parser.parse_args()

    saved_path = plot_sram_iv(args.data_dir, args.out, args.show)
    write_read_path, write_read_count = plot_write_read_subplots(
        args.data_dir, args.write_read_out, args.show
    )
    print(f"Saved plot: {saved_path}")
    print(f"Saved write-read subplot image: {write_read_path} ({write_read_count} charts)")


if __name__ == "__main__":
    main()
