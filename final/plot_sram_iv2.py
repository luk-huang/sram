from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = BASE_DIR / "sram_iv2"
DEFAULT_OUTPUT_DIR = BASE_DIR / "sram_iv2_plots"
DEFAULT_COMBINED_OUTPUT = BASE_DIR / "sram_iv2_all_plots_combined.png"


def _first_key_starting_with(container: dict[str, object], prefix: str) -> str:
    for key in sorted(container.keys()):
        if key.startswith(prefix):
            return key
    raise KeyError(f"Missing key starting with '{prefix}'")


def _extract_dataset(measurement_json: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int], str]:
    with measurement_json.open(encoding="utf-8") as handle:
        payload = json.load(handle)

    results_key = _first_key_starting_with(payload, "FinalResults_")
    results_block = payload[results_key]
    if not isinstance(results_block, dict) or not results_block:
        raise ValueError(f"Unexpected results structure in {measurement_json}")

    mode_key = sorted(results_block.keys())[0]
    mode_block = results_block[mode_key]
    if not isinstance(mode_block, dict) or "self" not in mode_block:
        raise ValueError(f"Missing mode/self block in {measurement_json}")

    self_block = mode_block["self"]
    if not isinstance(self_block, dict):
        raise ValueError(f"Invalid self block in {measurement_json}")

    times = np.asarray(self_block.get("timeVectors", []), dtype=float)
    all_voltages = np.asarray(self_block.get("allVoltages", []), dtype=float)
    all_currents = np.asarray(self_block.get("allCurrents", []), dtype=float)
    channels_raw = self_block.get("Channels", [])
    channels = [int(value) for value in channels_raw]

    if times.size == 0 or all_voltages.size == 0 or all_currents.size == 0:
        raise ValueError(f"Missing times/voltages/currents in {measurement_json}")

    if all_voltages.ndim != 2 or all_currents.ndim != 2:
        raise ValueError(f"Expected 2D voltage/current arrays in {measurement_json}")

    if all_voltages.shape[0] != times.shape[0] or all_currents.shape[0] != times.shape[0]:
        raise ValueError(f"Mismatched sample lengths in {measurement_json}")

    return times, all_voltages, all_currents, channels, mode_key


def _plot_single_dataset(measurement_json: Path, output_dir: Path) -> Path:
    times, voltages, currents, channels, mode_key = _extract_dataset(measurement_json)

    if voltages.shape[1] != currents.shape[1]:
        raise ValueError(f"Voltage/current channel count mismatch in {measurement_json}")

    channel_labels = channels if len(channels) == voltages.shape[1] else list(range(voltages.shape[1]))

    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    ax_v, ax_i = axes

    for idx in range(voltages.shape[1]):
        channel_label = f"Ch{channel_labels[idx]}"
        ax_v.plot(times, voltages[:, idx], linewidth=1.2, label=channel_label)
        ax_i.plot(times, np.abs(currents[:, idx]), linewidth=1.2, label=channel_label)

    run_name = measurement_json.parent.name
    ax_v.set_title(f"{run_name} ({mode_key})")
    ax_v.set_ylabel("Voltage (V)")
    ax_v.grid(True, alpha=0.25)
    ax_v.legend(loc="best", fontsize=8)

    ax_i.set_ylabel("|Current| (A)")
    ax_i.set_xlabel("Time (s)")
    ax_i.set_yscale("log")
    ax_i.grid(True, alpha=0.25)
    ax_i.legend(loc="best", fontsize=8)

    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{run_name}.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def generate_all_dataset_plots(data_dir: Path, output_dir: Path) -> list[Path]:
    measurement_json_paths = sorted(data_dir.rglob("MeasurementData.json"))
    generated: list[Path] = []

    for measurement_json in measurement_json_paths:
        try:
            generated.append(_plot_single_dataset(measurement_json, output_dir))
        except Exception as exc:
            print(f"Skipping {measurement_json}: {exc}")

    if not generated:
        raise ValueError(f"No plots were generated from {data_dir}")
    return generated


def generate_combined_contact_sheet(plot_paths: list[Path], output_path: Path) -> Path:
    if not plot_paths:
        raise ValueError("No plot paths provided for combined image.")

    plot_paths = sorted(plot_paths)
    n_plots = len(plot_paths)
    n_cols = 4
    n_rows = math.ceil(n_plots / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.6 * n_cols, 3.5 * n_rows))
    axes_array = np.atleast_1d(axes).ravel()

    for ax, plot_path in zip(axes_array, plot_paths):
        image = plt.imread(plot_path)
        ax.imshow(image)
        ax.set_title(plot_path.stem, fontsize=8)
        ax.axis("off")

    for idx in range(n_plots, len(axes_array)):
        fig.delaxes(axes_array[idx])

    fig.suptitle("SRAM IV2 - All Dataset Plots", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate per-dataset SRAM IV2 plots from MeasurementData.json files."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Folder containing SampleDCSeq run directories.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Folder to save one plot image per dataset.",
    )
    parser.add_argument(
        "--combined-out",
        type=Path,
        default=DEFAULT_COMBINED_OUTPUT,
        help="Output path for combined all-dataset contact sheet image.",
    )
    args = parser.parse_args()

    generated_paths = generate_all_dataset_plots(args.data_dir, args.out_dir)
    combined_path = generate_combined_contact_sheet(generated_paths, args.combined_out)
    print(f"Generated {len(generated_paths)} dataset plots in: {args.out_dir.resolve()}")
    print(f"Saved combined image: {combined_path}")


if __name__ == "__main__":
    main()
