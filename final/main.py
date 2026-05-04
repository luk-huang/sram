from __future__ import annotations

import argparse
import re
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter


BASE_DIR = Path(__file__).resolve().parent
READ_WINDOW_S = 1.25e-5  # 12.5 us
WL_BASELINE_WINDOW_S = 4e-6  # 4 us
WRITE1_INTEGRAL_SCALE = 3e-4

# Restrict the 3D plots (latency / write1-integral / latency-integral) to the
# WPU/Lacc sweep block captured on 2026-04-25 between these per-day sequence
# numbers (entries 55-76 in the timestamp-sorted candidate listing).
THREE_D_DATE = 20260425
THREE_D_SEQ_MIN = 193474
THREE_D_SEQ_MAX = 205137
# Run folders explicitly excluded from the 3D plots even when they fall within
# the date/sequence window above. Match against ``file_path.parent.name``.
THREE_D_EXCLUDED_RUNS: frozenset[str] = frozenset({
    "Run1_1_20260425_193474_write 0 read 0 write 1 read 1 on BL with WL 0V VDD 3V + DC",
})
DEFAULT_FILE = BASE_DIR / Path(
    "transient/SRAM_Wup50_Lacc50_L/SampleSRAM/Run1_1_20260425_204296_write 0 read 0 write 1 read 1 on BL with WL 0V VDD 3V + DC/MeasurementData.mat"
)


def _log(start_time: float, message: str) -> None:
    elapsed = perf_counter() - start_time
    print(f"[{elapsed:8.2f}s] {message}", flush=True)


def _normalize_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _normalize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_value(v) for v in value]
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            return [_normalize_value(v) for v in value.tolist()]
        return value.tolist()
    if hasattr(value, "__dict__") and not isinstance(value, (str, bytes)):
        return {
            k: _normalize_value(v)
            for k, v in vars(value).items()
            if not k.startswith("_")
        }
    return value


def _load_mat_payload(measurement_file: Path) -> dict:
    step_start = perf_counter()
    print(f"Loading MAT file: {measurement_file}", flush=True)
    loaded: Any
    try:
        from scipy.io import loadmat  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Loading .mat files requires scipy. Install it in your environment."
        ) from exc

    try:
        loaded = loadmat(
            measurement_file,
            simplify_cells=True,
            struct_as_record=False,
            squeeze_me=True,
        )
    except NotImplementedError:
        # MATLAB v7.3 MAT files are HDF5-backed; use mat73 for these.
        print("Detected MATLAB v7.3 format, falling back to mat73.", flush=True)
        try:
            import mat73  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "MATLAB v7.3 file detected. Install 'mat73' to read this file."
            ) from exc
        loaded = mat73.loadmat(str(measurement_file))
    print(f"MAT load complete in {perf_counter() - step_start:.2f}s", flush=True)

    normalize_start = perf_counter()
    print("Normalizing MAT payload into Python types...", flush=True)
    payload = {
        key: _normalize_value(value)
        for key, value in loaded.items()
        if not key.startswith("__")
    }
    print(f"Normalization complete in {perf_counter() - normalize_start:.2f}s", flush=True)
    if not isinstance(payload, dict):
        raise ValueError("Unexpected .mat payload format after conversion.")
    return payload


def _load_measurement_payload(measurement_file: Path) -> dict:
    if measurement_file.suffix.lower() != ".mat":
        raise ValueError("Only .mat files are supported.")
    payload = _load_mat_payload(measurement_file)

    if not isinstance(payload, dict):
        raise ValueError("Measurement payload must be a dictionary-like structure.")
    return payload


def _find_scope_block(payload: dict) -> tuple[str, dict]:
    def bundle_from_self_list(self_list: list[Any]) -> dict | None:
        channels: list[dict] = []
        channel_names: list[str] = []
        for idx, entry in enumerate(self_list):
            if not isinstance(entry, dict):
                continue
            channel_payload = entry.get("channels")
            if isinstance(channel_payload, dict):
                if "timeVector" in channel_payload and "voltageMatrix" in channel_payload:
                    channels.append(channel_payload)
                    raw_name = entry.get("chNames", f"channel_{idx}")
                    channel_names.append(str(raw_name))
        if channels:
            return {"channels": channels, "chNames": channel_names}
        return None

    def find_bundle(node: Any, node_label: str) -> tuple[str, dict] | None:
        if isinstance(node, dict):
            if "channels" in node and isinstance(node["channels"], list):
                return node_label, node

            if "self" in node:
                self_node = node["self"]
                if isinstance(self_node, dict):
                    if "channels" in self_node and isinstance(self_node["channels"], list):
                        return node_label, self_node
                elif isinstance(self_node, list):
                    bundle = bundle_from_self_list(self_node)
                    if bundle is not None:
                        return node_label, bundle

            for key, value in node.items():
                result = find_bundle(value, f"{node_label}/{key}")
                if result is not None:
                    return result

        elif isinstance(node, list):
            for idx, value in enumerate(node):
                result = find_bundle(value, f"{node_label}[{idx}]")
                if result is not None:
                    return result
        return None

    final_results = payload.get("FinalResults_001", {})
    if not isinstance(final_results, dict):
        raise ValueError("Missing or invalid 'FinalResults_001' section.")

    for block_name, block_payload in final_results.items():
        result = find_bundle(block_payload, block_name)
        if result is not None:
            return result

    raise ValueError("Could not find oscilloscope channel data in FinalResults_001.")


def _extract_waveform_matrix(channel_payload: dict) -> tuple[np.ndarray, np.ndarray]:
    time_vector = np.asarray(channel_payload["timeVector"], dtype=float)
    voltage_matrix = np.asarray(channel_payload["voltageMatrix"], dtype=float)

    if voltage_matrix.ndim != 2:
        raise ValueError("Expected a 2D voltageMatrix in oscilloscope channel data.")

    # Some exports are [time, sample], others are [sample, time].
    if voltage_matrix.shape[0] == time_vector.size:
        waveform_matrix = voltage_matrix
    elif voltage_matrix.shape[1] == time_vector.size:
        waveform_matrix = voltage_matrix.T
    else:
        raise ValueError(
            "timeVector length does not match either voltageMatrix dimension."
        )

    return time_vector, waveform_matrix


def _operation_sequence_pattern() -> list[str]:
    sequence: list[str] = []
    for _ in range(10):
        for j in range(1, 6):
            sequence.extend(["write0"] * j)
            sequence.extend(["read1"] * j)
            sequence.extend(["write1"] * j)
            sequence.extend(["read2"] * j)
    return sequence


OPERATION_SEQUENCE = _operation_sequence_pattern()


def _group_samples_by_pattern(total_samples: int) -> tuple[dict[str, list[int]], list[int]]:
    groups: dict[str, list[int]] = {
        "write0": [],
        "read1": [],
        "write1": [],
        "read2": [],
    }
    if total_samples <= 1:
        return groups, []

    # Sample index 0 is an aggregate/average frame and should not be grouped.
    usable_sample_indices = list(range(1, total_samples))
    if not OPERATION_SEQUENCE:
        return groups, usable_sample_indices

    # Repeat the pattern until all usable samples are assigned.
    for local_idx, sample_idx in enumerate(usable_sample_indices):
        operation = OPERATION_SEQUENCE[local_idx % len(OPERATION_SEQUENCE)]
        groups[operation].append(sample_idx)

    unassigned: list[int] = []
    return groups, unassigned


def _operation_labels_for_usable_samples(usable_count: int) -> list[str]:
    if usable_count <= 0:
        return []
    if not OPERATION_SEQUENCE:
        return []
    return [OPERATION_SEQUENCE[i % len(OPERATION_SEQUENCE)] for i in range(usable_count)]


def _first_indices_of_consecutive_runs(
    sample_indices: list[int], operation_labels: list[str], target_label: str
) -> list[int]:
    selected: list[int] = []
    previous: str | None = None
    for sample_idx, label in zip(sample_indices, operation_labels):
        if label == target_label and previous != target_label:
            selected.append(sample_idx)
        previous = label
    return selected


def _operation_first_indices(total_samples: int, target_label: str) -> list[int]:
    if total_samples <= 1:
        return []
    usable_indices = list(range(1, total_samples))
    op_labels = _operation_labels_for_usable_samples(len(usable_indices))
    return _first_indices_of_consecutive_runs(usable_indices, op_labels, target_label)


def _operation_first_means(
    channel_entries: list[tuple[str, np.ndarray, np.ndarray]],
    total_samples: int,
    target_label: str,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], int]:
    selected_indices = _operation_first_indices(total_samples, target_label)
    if not selected_indices:
        return {}, 0
    means: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for channel_name, time_vector, waveform_matrix in channel_entries:
        means[channel_name] = (
            time_vector,
            np.mean(waveform_matrix[:, selected_indices], axis=1),
        )
    return means, len(selected_indices)


def _extract_read1_averages(
    measurement_file: Path,
    downsample: int,
) -> tuple[str, dict[str, tuple[np.ndarray, np.ndarray]], int, int]:
    block_name, channel_entries, total_samples = _extract_channel_entries_from_file(
        measurement_file
    )
    read1_means, read1_count = _extract_read1_means_from_entries(
        channel_entries, total_samples, downsample
    )
    return block_name, read1_means, read1_count, total_samples


def _crossing_time(
    time_vec: np.ndarray, waveform: np.ndarray, threshold: float, direction: str
) -> float | None:
    if time_vec.size != waveform.size or time_vec.size < 2:
        return None

    if direction == "rising":
        mask = waveform >= threshold
    elif direction == "falling":
        mask = waveform <= threshold
    else:
        raise ValueError("direction must be 'rising' or 'falling'")

    indices = np.where(mask)[0]
    if indices.size == 0:
        return None

    idx = int(indices[0])
    if idx == 0:
        return float(time_vec[0])

    t0 = float(time_vec[idx - 1])
    t1 = float(time_vec[idx])
    y0 = float(waveform[idx - 1])
    y1 = float(waveform[idx])
    if np.isclose(y1, y0):
        return t1

    alpha = (threshold - y0) / (y1 - y0)
    alpha = min(max(alpha, 0.0), 1.0)
    return t0 + alpha * (t1 - t0)


def _compute_latency_from_read1_means(
    read1_means: dict[str, tuple[np.ndarray, np.ndarray]]
) -> tuple[float | None, float | None, float | None]:
    wl_key = next((k for k in read1_means if k.upper() == "WL"), None)
    bl_key = next((k for k in read1_means if k.upper() == "BL"), None)
    if wl_key is None or bl_key is None:
        return None, None, None

    wl_time, wl_wave = read1_means[wl_key]
    bl_time, bl_wave = read1_means[bl_key]

    wl_baseline_mask = wl_time <= WL_BASELINE_WINDOW_S
    if np.any(wl_baseline_mask):
        wl_min_early = float(np.min(wl_wave[wl_baseline_mask]))
    else:
        wl_min_early = float(np.min(wl_wave))
    wl_max = float(np.max(wl_wave))
    wl_half_max = wl_min_early + 0.5 * (wl_max - wl_min_early)

    bl_baseline_mask = bl_time <= WL_BASELINE_WINDOW_S
    if np.any(bl_baseline_mask):
        bl_min_early = float(np.min(bl_wave[bl_baseline_mask]))
    else:
        bl_min_early = float(np.min(bl_wave))
    bl_90_min = 0.9 * bl_min_early

    t_wl_half = _crossing_time(wl_time, wl_wave, wl_half_max, direction="rising")
    t_bl_90 = _crossing_time(bl_time, bl_wave, bl_90_min, direction="falling")
    if t_wl_half is None or t_bl_90 is None:
        return t_wl_half, t_bl_90, None

    return t_wl_half, t_bl_90, (t_bl_90 - t_wl_half)


def _compute_write0_latency_from_write0_means(
    write0_means: dict[str, tuple[np.ndarray, np.ndarray]]
) -> tuple[float | None, float | None, float | None]:
    """Return ``(t_wl_half, t_bl_settle, write0_latency_seconds)``.

    The write0 latency is measured from the WL pulse rising 50% point to the
    moment the BL spike (parasitic disturbance from WL switching) decays back
    to within 10% of its pre-pulse baseline. Both the start and the settle
    threshold are computed on the same waveforms used by the write0-first
    average plot so the markers stay consistent across views.
    """
    wl_key = next((k for k in write0_means if k.upper() == "WL"), None)
    bl_key = next((k for k in write0_means if k.upper() == "BL"), None)
    if wl_key is None or bl_key is None:
        return None, None, None

    wl_time, wl_wave = write0_means[wl_key]
    bl_time, bl_wave = write0_means[bl_key]

    wl_baseline_mask = wl_time <= WL_BASELINE_WINDOW_S
    if np.any(wl_baseline_mask):
        wl_min_early = float(np.min(wl_wave[wl_baseline_mask]))
    else:
        wl_min_early = float(np.min(wl_wave))
    wl_max = float(np.max(wl_wave))
    wl_half_max = wl_min_early + 0.5 * (wl_max - wl_min_early)

    t_wl_half = _crossing_time(wl_time, wl_wave, wl_half_max, direction="rising")
    if t_wl_half is None:
        return None, None, None

    bl_baseline_mask = bl_time <= WL_BASELINE_WINDOW_S
    if np.any(bl_baseline_mask):
        bl_baseline = float(np.mean(bl_wave[bl_baseline_mask]))
    else:
        bl_baseline = float(bl_wave[0])

    # Search for the BL spike strictly after WL has begun rising.
    after_start_mask = bl_time >= t_wl_half
    if not np.any(after_start_mask):
        return t_wl_half, None, None
    sub_time = bl_time[after_start_mask]
    sub_wave = bl_wave[after_start_mask]

    bl_peak_idx = int(np.argmax(sub_wave))
    bl_peak = float(sub_wave[bl_peak_idx])
    if bl_peak <= bl_baseline:
        return t_wl_half, None, None
    t_bl_peak = float(sub_time[bl_peak_idx])

    bl_settle_threshold = bl_baseline + 0.1 * (bl_peak - bl_baseline)

    after_peak_mask = sub_time >= t_bl_peak
    settle_time = sub_time[after_peak_mask]
    settle_wave = sub_wave[after_peak_mask]
    t_bl_settle = _crossing_time(
        settle_time, settle_wave, bl_settle_threshold, direction="falling"
    )
    if t_bl_settle is None:
        return t_wl_half, None, None

    return t_wl_half, t_bl_settle, (t_bl_settle - t_wl_half)


def _dataset_folder_label(file_path: Path) -> str:
    for part in file_path.parts:
        if part.startswith("SRAM_"):
            return part
    return (
        file_path.parent.parent.name
        if file_path.parent.parent.name
        else file_path.parent.name
    )


def _extract_wup_lacc(folder_label: str) -> tuple[float, float] | None:
    match = re.search(r"SRAM_Wup(\d+)_Lacc(\d+)", folder_label)
    if not match:
        return None
    return float(match.group(1)), float(match.group(2))


def _dataset_timestamp_key(file_path: Path) -> tuple[int, int, str]:
    """Return a chronologically sortable key for a dataset.

    Run folders are named like ``Run1_1_20260425_204296_<rest>`` where the
    eight-digit field is the date (YYYYMMDD) and the next integer is a
    monotonically increasing per-day sequence/time. Falls back to lexical
    order on the run-folder name when the pattern doesn't match.
    """
    run_folder = file_path.parent.name
    match = re.search(r"Run\d+_\d+_(\d{8})_(\d+)", run_folder)
    if match:
        return (int(match.group(1)), int(match.group(2)), run_folder)
    return (0, 0, run_folder)


def _dataset_display_name(file_path: Path) -> str:
    """Human-readable dataset identifier (folder label + run folder)."""
    return f"{_dataset_folder_label(file_path)} | {file_path.parent.name}"


def _is_dataset_in_3d_range(file_path: Path) -> bool:
    """Path-only filter restricting 3D plots to the WPU/Lacc sweep block."""
    if file_path.parent.name in THREE_D_EXCLUDED_RUNS:
        return False
    date, seq, _ = _dataset_timestamp_key(file_path)
    return date == THREE_D_DATE and THREE_D_SEQ_MIN <= seq <= THREE_D_SEQ_MAX


def _print_sorted_dataset_listing(
    folder: Path,
    label: str,
    file_filter: Callable[[Path], bool] | None = None,
) -> list[Path]:
    """Enumerate candidate dataset files, sort by timestamp, and print them.

    Called up front before any MAT loading so the user can see which datasets
    will be considered before slow per-file processing begins. ``file_filter``
    optionally restricts the listing (and the downstream pipeline) to a subset.
    """
    files = sorted(_enumerate_mat_files(folder), key=_dataset_timestamp_key)
    if file_filter is not None:
        files = [p for p in files if file_filter(p)]
    print(
        f"\n=== {label}: {len(files)} candidate datasets "
        f"(sorted by timestamp, before processing) ==="
    )
    for idx, file_path in enumerate(files, start=1):
        print(f"  {idx:3d}. {_dataset_display_name(file_path)}")
    print(flush=True)
    return files


def _extract_vdd_from_path(file_path: Path) -> float | None:
    match = re.search(r"VDD\s*([0-9]+(?:\.[0-9]+)?)V", str(file_path), flags=re.IGNORECASE)
    if not match:
        return None
    return float(match.group(1))


def _include_dataset_for_latency(file_path: Path, total_samples: int) -> bool:
    return "VDD 3V" in str(file_path) and total_samples == 601


def _sanitize_for_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")


def _enumerate_mat_files(folder: Path) -> list[Path]:
    mat_files = sorted(folder.rglob("MeasurementData.mat"))
    if not mat_files:
        raise ValueError(f"No MeasurementData.mat files found under {folder}")
    return mat_files


def _wl_bl_from_entries(
    channel_entries: list[tuple[str, np.ndarray, np.ndarray]],
) -> tuple[
    tuple[str, np.ndarray, np.ndarray] | None, tuple[str, np.ndarray, np.ndarray] | None
]:
    wl_entry = next((entry for entry in channel_entries if entry[0].upper() == "WL"), None)
    bl_entry = next((entry for entry in channel_entries if entry[0].upper() == "BL"), None)
    return wl_entry, bl_entry


def _wl_bl_from_means(
    channel_means: dict[str, tuple[np.ndarray, np.ndarray]]
) -> tuple[tuple[np.ndarray, np.ndarray] | None, tuple[np.ndarray, np.ndarray] | None]:
    wl_data = next((v for k, v in channel_means.items() if k.upper() == "WL"), None)
    bl_data = next((v for k, v in channel_means.items() if k.upper() == "BL"), None)
    return wl_data, bl_data


def _per_dataset_png_path(output_folder: Path, file_path: Path) -> Path:
    folder_label = _dataset_folder_label(file_path)
    run_label = file_path.parent.name
    safe_name = _sanitize_for_filename(f"{folder_label}__{run_label}")
    return output_folder / f"{safe_name}.png"


def _create_wl_bl_axes() -> tuple[plt.Figure, Any, Any]:
    fig, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(12, 6),
        sharex=True,
        squeeze=False,
    )
    return fig, axes[0, 0], axes[1, 0]


def _style_wl_bl_axes(wl_ax: Any, bl_ax: Any, wl_label: str, bl_label: str) -> None:
    wl_ax.set_ylabel(wl_label)
    bl_ax.set_ylabel(bl_label)
    bl_ax.set_xlabel("Time (s)")
    wl_ax.set_xlim(0.0, READ_WINDOW_S)
    bl_ax.set_xlim(0.0, READ_WINDOW_S)
    wl_ax.grid(True, alpha=0.2)
    bl_ax.grid(True, alpha=0.2)


def _save_figure(fig: plt.Figure, output_path: Path, dpi: int, tight_layout: bool) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if tight_layout:
        fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def _extract_channel_entries_from_file(
    measurement_file: Path,
) -> tuple[str, list[tuple[str, np.ndarray, np.ndarray]], int]:
    payload = _load_measurement_payload(measurement_file)
    block_name, scope_block = _find_scope_block(payload)
    channels = scope_block["channels"]
    channel_names = scope_block.get("chNames", [])
    if not channels:
        raise ValueError("No channels found in oscilloscope data block.")

    channel_entries: list[tuple[str, np.ndarray, np.ndarray]] = []
    sample_count: int | None = None
    for idx, channel_payload in enumerate(channels):
        time_vector, waveform_matrix = _extract_waveform_matrix(channel_payload)
        if sample_count is None:
            sample_count = waveform_matrix.shape[1]
        elif sample_count != waveform_matrix.shape[1]:
            raise ValueError("All channels must have the same number of samples.")
        channel_name = (
            channel_names[idx] if idx < len(channel_names) else f"channel_{idx}"
        )
        channel_entries.append((channel_name, time_vector, waveform_matrix))

    total_samples = sample_count if sample_count is not None else 0
    if total_samples == 0:
        raise ValueError("No samples found in oscilloscope data block.")
    return block_name, channel_entries, total_samples


def _extract_read1_means_from_entries(
    channel_entries: list[tuple[str, np.ndarray, np.ndarray]],
    total_samples: int,
    downsample: int,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], int]:
    grouped_indices, _ = _group_samples_by_pattern(total_samples)
    read1_indices = grouped_indices.get("read1", [])
    if not read1_indices:
        raise ValueError("No read1 samples found for this file.")

    effective_downsample = max(1, downsample)
    read1_means: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for channel_name, time_vector, waveform_matrix in channel_entries:
        mean_waveform = np.mean(waveform_matrix[:, read1_indices], axis=1)
        read1_means[channel_name] = (
            time_vector[::effective_downsample],
            mean_waveform[::effective_downsample],
        )
    return read1_means, len(read1_indices)


def _iter_filtered_datasets(
    folder: Path,
    start_time: float,
    file_filter: Callable[[Path], bool] | None = None,
) -> list[tuple[Path, str, list[tuple[str, np.ndarray, np.ndarray]], int]]:
    rows: list[tuple[Path, str, list[tuple[str, np.ndarray, np.ndarray]], int]] = []
    for file_path in _enumerate_mat_files(folder):
        if file_filter is not None and not file_filter(file_path):
            continue
        try:
            block_name, channel_entries, total_samples = _extract_channel_entries_from_file(
                file_path
            )
            if not _include_dataset_for_latency(file_path, total_samples):
                continue
            rows.append((file_path, block_name, channel_entries, total_samples))
        except Exception as exc:
            _log(start_time, f"Skipping {file_path}: {exc}")

    return rows


def _scaled_integral_vus(time_vec: np.ndarray, waveform: np.ndarray) -> float | None:
    mask = time_vec <= READ_WINDOW_S
    if not np.any(mask):
        return None
    integral_vs = float(np.trapezoid(waveform[mask], time_vec[mask]))
    return integral_vs * 1e12 * WRITE1_INTEGRAL_SCALE


def _save_3d_plot_with_optional_gif(
    fig: plt.Figure,
    ax: Any,
    output_path: Path,
    dpi: int,
    gif_output_path: Path | None,
    start_time: float,
    gif_label: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)

    if gif_output_path is not None:
        gif_output_path.parent.mkdir(parents=True, exist_ok=True)
        _log(start_time, f"Saving {gif_label} spinning GIF to {gif_output_path} ...")

        def _update(angle: float) -> None:
            ax.view_init(elev=25, azim=angle)

        animation = FuncAnimation(
            fig,
            _update,
            frames=np.linspace(0, 360, 144, endpoint=False),
            interval=160,
            repeat=True,
        )
        animation.save(gif_output_path, writer=PillowWriter(fps=12), dpi=dpi)
        _log(start_time, f"Saved {gif_label} spinning GIF: {gif_output_path}")

def export_individual_read1_plots_per_dataset(
    folder: Path,
    output_folder: Path,
    downsample: int,
    dpi: int,
) -> list[Path]:
    start_time = perf_counter()
    _log(start_time, f"Exporting per-dataset individual read1 plots from {folder}")
    output_folder.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    effective_downsample = max(1, downsample)

    for file_path, block_name, channel_entries, total_samples in _iter_filtered_datasets(
        folder, start_time
    ):
        grouped_indices, _ = _group_samples_by_pattern(total_samples)
        read1_indices = grouped_indices.get("read1", [])
        if not read1_indices:
            _log(start_time, f"Skipping {file_path}: no read1 samples found.")
            continue

        wl_entry, bl_entry = _wl_bl_from_entries(channel_entries)
        if wl_entry is None or bl_entry is None:
            _log(start_time, f"Skipping {file_path}: WL/BL channels missing.")
            continue

        folder_label = _dataset_folder_label(file_path)
        run_label = file_path.parent.name
        output_path = _per_dataset_png_path(output_folder, file_path)
        fig, wl_ax, bl_ax = _create_wl_bl_axes()
        wl_name, wl_time, wl_matrix = wl_entry
        bl_name, bl_time, bl_matrix = bl_entry

        for sample_idx in read1_indices:
            wl_ax.plot(
                wl_time[::effective_downsample],
                wl_matrix[:, sample_idx][::effective_downsample],
                color="tab:blue",
                alpha=0.25,
                linewidth=0.7,
            )
            bl_ax.plot(
                bl_time[::effective_downsample],
                bl_matrix[:, sample_idx][::effective_downsample],
                color="tab:red",
                alpha=0.25,
                linewidth=0.7,
            )

        _style_wl_bl_axes(wl_ax, bl_ax, f"{wl_name} (V)", f"{bl_name} (V)")
        wl_ax.set_title(
            f"{folder_label} | {run_label} | {block_name} | read1 individual traces ({len(read1_indices)})"
        )
        _save_figure(fig, output_path, dpi, tight_layout=True)
        saved_paths.append(output_path)
        _log(start_time, f"Saved read1 individual plot: {output_path}")

    _log(start_time, f"Done exporting {len(saved_paths)} read1 individual plots.")
    return saved_paths


def export_write0_first_average_plots_per_dataset(
    folder: Path,
    output_folder: Path,
    downsample: int,
    dpi: int,
) -> list[Path]:
    start_time = perf_counter()
    _log(start_time, f"Exporting per-dataset write0-first average plots from {folder}")
    output_folder.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    effective_downsample = max(1, downsample)

    for file_path, block_name, channel_entries, total_samples in _iter_filtered_datasets(
        folder, start_time
    ):
        write0_first_indices = _operation_first_indices(total_samples, "write0")
        if not write0_first_indices:
            _log(start_time, f"Skipping {file_path}: no write0-first indices found.")
            continue

        wl_entry, bl_entry = _wl_bl_from_entries(channel_entries)
        if wl_entry is None or bl_entry is None:
            _log(start_time, f"Skipping {file_path}: WL/BL channels missing.")
            continue

        folder_label = _dataset_folder_label(file_path)
        run_label = file_path.parent.name
        output_path = _per_dataset_png_path(output_folder, file_path)
        fig, wl_ax, bl_ax = _create_wl_bl_axes()
        wl_name, wl_time, wl_matrix = wl_entry
        bl_name, bl_time, bl_matrix = bl_entry
        wl_mean = np.mean(wl_matrix[:, write0_first_indices], axis=1)
        bl_mean = np.mean(bl_matrix[:, write0_first_indices], axis=1)

        wl_ax.plot(
            wl_time[::effective_downsample],
            wl_mean[::effective_downsample],
            color="tab:blue",
            linewidth=1.2,
            label=f"{wl_name} mean",
        )
        bl_ax.plot(
            bl_time[::effective_downsample],
            bl_mean[::effective_downsample],
            color="tab:red",
            linewidth=1.2,
            label=f"{bl_name} mean",
        )

        _style_wl_bl_axes(wl_ax, bl_ax, f"{wl_name} (V)", f"{bl_name} (V)")
        wl_ax.legend(loc="upper right")
        bl_ax.legend(loc="upper right")

        write0_means_full = {
            wl_name: (wl_time, wl_mean),
            bl_name: (bl_time, bl_mean),
        }
        t_wl_half, t_bl_settle, write0_latency = _compute_write0_latency_from_write0_means(
            write0_means_full
        )
        title_suffix = ""
        if write0_latency is not None:
            wl_ax.axvline(t_wl_half, color="tab:green", linestyle="--", linewidth=0.8)
            bl_ax.axvline(t_wl_half, color="tab:green", linestyle="--", linewidth=0.8)
            wl_ax.axvline(t_bl_settle, color="tab:purple", linestyle="--", linewidth=0.8)
            bl_ax.axvline(t_bl_settle, color="tab:purple", linestyle="--", linewidth=0.8)
            title_suffix = f" | write0 latency={write0_latency * 1e9:.3f} ns"

        wl_ax.set_title(
            f"{folder_label} | {run_label} | {block_name} | write0-first mean "
            f"({len(write0_first_indices)} samples){title_suffix}"
        )
        _save_figure(fig, output_path, dpi, tight_layout=True)
        saved_paths.append(output_path)
        _log(
            start_time,
            (
                f"Saved write0-first average plot: {output_path}"
                + (
                    f" | write0 latency={write0_latency * 1e9:.3f} ns"
                    if write0_latency is not None
                    else " | write0 latency unavailable"
                )
            ),
        )

    _log(start_time, f"Done exporting {len(saved_paths)} write0-first average plots.")
    return saved_paths


def export_write1_first_average_plots_per_dataset(
    folder: Path,
    output_folder: Path,
    downsample: int,
    dpi: int,
) -> list[Path]:
    start_time = perf_counter()
    _log(start_time, f"Exporting per-dataset write1-first average plots from {folder}")
    output_folder.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    effective_downsample = max(1, downsample)

    for file_path, block_name, channel_entries, total_samples in _iter_filtered_datasets(
        folder, start_time
    ):
        write1_means, write1_count = _operation_first_means(
            channel_entries, total_samples, "write1"
        )
        if write1_count == 0:
            _log(start_time, f"Skipping {file_path}: no write1-first indices found.")
            continue

        wl_data, bl_data = _wl_bl_from_means(write1_means)
        if wl_data is None or bl_data is None:
            _log(start_time, f"Skipping {file_path}: WL/BL channels missing.")
            continue

        folder_label = _dataset_folder_label(file_path)
        run_label = file_path.parent.name
        output_path = _per_dataset_png_path(output_folder, file_path)
        wl_time, wl_mean = wl_data
        bl_time, bl_mean = bl_data
        fig, wl_ax, bl_ax = _create_wl_bl_axes()
        wl_ax.plot(
            wl_time[::effective_downsample],
            wl_mean[::effective_downsample],
            color="tab:blue",
            linewidth=1.2,
            label="WL mean",
        )
        bl_ax.plot(
            bl_time[::effective_downsample],
            bl_mean[::effective_downsample],
            color="tab:red",
            linewidth=1.2,
            label="BL mean",
        )

        _style_wl_bl_axes(wl_ax, bl_ax, "WL (V)", "BL (V)")
        wl_ax.legend(loc="upper right")
        bl_ax.legend(loc="upper right")
        wl_ax.set_title(
            f"{folder_label} | {run_label} | {block_name} | write1-first mean ({write1_count} samples)"
        )
        _save_figure(fig, output_path, dpi, tight_layout=True)
        saved_paths.append(output_path)
        _log(start_time, f"Saved write1-first average plot: {output_path}")

    _log(start_time, f"Done exporting {len(saved_paths)} write1-first average plots.")
    return saved_paths


def plot_write1_integral_3d_from_folder(
    folder: Path,
    output_path: Path,
    dpi: int,
    gif_output_path: Path | None = None,
) -> Path:
    start_time = perf_counter()
    _log(start_time, f"Building write0 integral 3D plot from {folder}")

    _print_sorted_dataset_listing(
        folder, "Write0-integral 3D plot", file_filter=_is_dataset_in_3d_range
    )

    wup_vals: list[float] = []
    lacc_vals: list[float] = []
    bl_integrals_vus: list[float] = []

    rows = sorted(
        _iter_filtered_datasets(
            folder, start_time, file_filter=_is_dataset_in_3d_range
        ),
        key=lambda row: _dataset_timestamp_key(row[0]),
    )


    for file_path, block_name, channel_entries, total_samples in rows:
        folder_label = _dataset_folder_label(file_path)
        parsed = _extract_wup_lacc(folder_label)
        if parsed is None:
            continue

        write0_means, write0_count = _operation_first_means(
            channel_entries, total_samples, "write0"
        )
        if write0_count == 0:
            continue
        _wl_data, bl_data = _wl_bl_from_means(write0_means)
        if bl_data is None:
            continue
        bl_time, bl_mean = bl_data
        integral_vus = _scaled_integral_vus(bl_time, bl_mean)
        if integral_vus is None:
            continue

        wup, lacc = parsed
        wup_vals.append(wup)
        lacc_vals.append(lacc)
        bl_integrals_vus.append(integral_vus)
        _log(
            start_time,
            (
                f"{folder_label} | {block_name}: "
                f"write0 integral(scaled)={integral_vus:.6f} V*us"
            ),
        )

    if not bl_integrals_vus:
        raise ValueError("No valid datasets found for write0 integral 3D plot.")

    _log(start_time, "Raw write0-integral points to be plotted (WPU, Lacc, scaled_integral V*us):")
    for wup, lacc, integral_vus in zip(wup_vals, lacc_vals, bl_integrals_vus):
        _log(start_time, f"  ({wup:.3f}, {lacc:.3f}, {integral_vus:.9f})")

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(
        wup_vals,
        lacc_vals,
        bl_integrals_vus,
        color="tab:blue",
        s=40,
        depthshade=True,
    )
    ax.set_title(
        "Write0 BL Integral (scaled) vs WPU and Lacc (VDD 3V, 601 samples)"
    )
    ax.set_xlabel("WPU")
    ax.set_ylabel("Lacc")
    ax.set_zlabel("BL Integral (scaled V*us)")

    _save_3d_plot_with_optional_gif(
        fig,
        ax,
        output_path,
        dpi,
        gif_output_path,
        start_time,
        "write0 integral",
    )
    plt.close(fig)
    _log(start_time, f"Saved write0 integral 3D figure: {output_path}")
    return output_path


def plot_latency_integral_3d_from_folder(
    folder: Path,
    output_path: Path,
    dpi: int,
    gif_output_path: Path | None = None,
) -> Path:
    start_time = perf_counter()
    _log(start_time, f"Building latency-integral 3D plot from {folder}")

    _print_sorted_dataset_listing(
        folder, "Latency-integral 3D plot", file_filter=_is_dataset_in_3d_range
    )

    wup_vals: list[float] = []
    latency_ns_vals: list[float] = []
    lacc_vals: list[float] = []
    integral_scaled_vals: list[float] = []

    rows = sorted(
        _iter_filtered_datasets(
            folder, start_time, file_filter=_is_dataset_in_3d_range
        ),
        key=lambda row: _dataset_timestamp_key(row[0]),
    )

    for file_path, block_name, channel_entries, total_samples in rows:
        folder_label = _dataset_folder_label(file_path)
        parsed = _extract_wup_lacc(folder_label)
        if parsed is None:
            continue
        wup, lacc = parsed

        read1_means, _read1_count = _extract_read1_means_from_entries(
            channel_entries, total_samples, downsample=1
        )
        _t_wl_half, _t_bl_90, latency = _compute_latency_from_read1_means(read1_means)
        if latency is None:
            continue
        latency_ns = latency * 1e9

        write0_means, write0_count = _operation_first_means(
            channel_entries, total_samples, "write0"
        )
        if write0_count == 0:
            continue
        _wl_data, bl_data = _wl_bl_from_means(write0_means)
        if bl_data is None:
            continue
        bl_time, bl_mean = bl_data
        integral_scaled = _scaled_integral_vus(bl_time, bl_mean)
        if integral_scaled is None:
            continue

        wup_vals.append(wup)
        latency_ns_vals.append(latency_ns)
        lacc_vals.append(lacc)
        integral_scaled_vals.append(integral_scaled)
        _log(
            start_time,
            (
                f"{folder_label} | {block_name}: "
                f"latency={latency_ns:.3f} ns, "
                f"scaled integral={integral_scaled:.6f}"
            ),
        )

    if not integral_scaled_vals:
        raise ValueError("No valid datasets found for latency-integral 3D plot.")

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    scatter = ax.scatter(
        wup_vals,
        lacc_vals,
        latency_ns_vals,
        c=integral_scaled_vals,
        cmap="viridis",
        s=45,
        depthshade=True,
    )
    ax.set_title("3D: WPU vs Lacc vs Latency (color=Energy (pJ))")
    ax.set_xlabel("WPU")
    ax.set_ylabel("Lacc")
    ax.set_zlabel("Read Latency (ns)")
    fig.colorbar(
        scatter,
        ax=ax,
        shrink=0.72,
        pad=0.12,
        label="Energy (pJ)",
    )

    _save_3d_plot_with_optional_gif(
        fig,
        ax,
        output_path,
        dpi,
        gif_output_path,
        start_time,
        "latency-integral",
    )
    plt.close(fig)
    _log(start_time, f"Saved latency-integral 3D figure: {output_path}")
    return output_path


def _three_d_filtered_sorted_rows(
    folder: Path, start_time: float
) -> list[tuple[Path, str, list[tuple[str, np.ndarray, np.ndarray]], int]]:
    """Same filter+sort used by the three 3D plots, factored for grid plots."""
    return sorted(
        _iter_filtered_datasets(
            folder, start_time, file_filter=_is_dataset_in_3d_range
        ),
        key=lambda row: _dataset_timestamp_key(row[0]),
    )


def _make_dataset_grid_axes(
    n_datasets: int, ncols: int = 4, cell_size: tuple[float, float] = (4.5, 3.0)
) -> tuple[plt.Figure, list[Any]]:
    nrows = (n_datasets + ncols - 1) // ncols
    fig, axes_2d = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(ncols * cell_size[0], nrows * cell_size[1]),
        squeeze=False,
        sharex=True,
    )
    axes_flat = [axes_2d[r, c] for r in range(nrows) for c in range(ncols)]
    for spare in axes_flat[n_datasets:]:
        spare.set_visible(False)
    return fig, axes_flat[:n_datasets]


def plot_3d_first_n_samples_grid_from_folder(
    folder: Path,
    output_path: Path,
    dpi: int,
    n_samples: int = 100,
    downsample: int = 10,
) -> Path:
    start_time = perf_counter()
    _log(
        start_time,
        f"Building per-dataset first-{n_samples}-samples grid plot from {folder}",
    )

    rows = _three_d_filtered_sorted_rows(folder, start_time)
    if not rows:
        raise ValueError(
            "No datasets matched the 3D filter for first-N-samples grid."
        )

    effective_downsample = max(1, downsample)
    fig, axes = _make_dataset_grid_axes(len(rows))

    for ax, (file_path, _block_name, channel_entries, total_samples) in zip(axes, rows):
        wl_entry, bl_entry = _wl_bl_from_entries(channel_entries)
        if wl_entry is None or bl_entry is None:
            ax.set_visible(False)
            continue
        wl_name, wl_time, wl_matrix = wl_entry
        bl_name, bl_time, bl_matrix = bl_entry

        wl_ax = ax.twinx()

        # Skip column 0 (aggregate frame); take up to the next n_samples columns.
        first_indices = list(range(1, min(1 + n_samples, total_samples)))
        for sample_idx in first_indices:
            ax.plot(
                bl_time[::effective_downsample],
                bl_matrix[:, sample_idx][::effective_downsample],
                color="tab:red",
                alpha=0.2,
                linewidth=0.6,
            )
            wl_ax.plot(
                wl_time[::effective_downsample],
                wl_matrix[:, sample_idx][::effective_downsample],
                color="tab:blue",
                alpha=0.2,
                linewidth=0.6,
            )

        ax.set_title(
            f"{_dataset_display_name(file_path)[:50]} ({len(first_indices)} traces)",
            fontsize=7,
        )
        ax.grid(True, alpha=0.2)
        ax.tick_params(axis="x", labelsize=7)
        ax.tick_params(axis="y", labelsize=7, colors="tab:red")
        wl_ax.tick_params(axis="y", labelsize=7, colors="tab:blue")
        ax.set_xlabel("Time (s)", fontsize=7)
        ax.set_ylabel(f"{bl_name} (V)", fontsize=7, color="tab:red")
        wl_ax.set_ylabel(f"{wl_name} (V)", fontsize=7, color="tab:blue")

    fig.suptitle(
        f"First {n_samples} samples per dataset "
        "(BL=red, left axis; WL=blue, right axis)",
        fontsize=12,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    _log(
        start_time,
        f"Saved first-{n_samples}-samples grid: {output_path}",
    )
    return output_path


def plot_3d_average_waveform_grid_from_folder(
    folder: Path,
    output_path: Path,
    dpi: int,
    downsample: int = 10,
) -> Path:
    start_time = perf_counter()
    _log(
        start_time,
        f"Building per-dataset average-waveform grid plot from {folder}",
    )

    rows = _three_d_filtered_sorted_rows(folder, start_time)
    if not rows:
        raise ValueError(
            "No datasets matched the 3D filter for average-waveform grid."
        )

    effective_downsample = max(1, downsample)
    fig, axes = _make_dataset_grid_axes(len(rows))

    for ax, (file_path, _block_name, channel_entries, total_samples) in zip(axes, rows):
        wl_entry, bl_entry = _wl_bl_from_entries(channel_entries)
        if wl_entry is None or bl_entry is None:
            ax.set_visible(False)
            continue
        wl_name, wl_time, wl_matrix = wl_entry
        bl_name, bl_time, bl_matrix = bl_entry

        # Mean across all real sweeps (skip aggregate column 0).
        usable_indices = list(range(1, total_samples))
        if not usable_indices:
            ax.set_visible(False)
            continue
        wl_mean = np.mean(wl_matrix[:, usable_indices], axis=1)
        bl_mean = np.mean(bl_matrix[:, usable_indices], axis=1)

        wl_ax = ax.twinx()

        ax.plot(
            bl_time[::effective_downsample],
            bl_mean[::effective_downsample],
            color="tab:red",
            linewidth=1.0,
            label=bl_name,
        )
        wl_ax.plot(
            wl_time[::effective_downsample],
            wl_mean[::effective_downsample],
            color="tab:blue",
            linewidth=1.0,
            label=wl_name,
        )

        ax.set_title(
            f"{_dataset_display_name(file_path)[:50]} (mean of {len(usable_indices)})",
            fontsize=7,
        )
        ax.grid(True, alpha=0.2)
        ax.tick_params(axis="x", labelsize=7)
        ax.tick_params(axis="y", labelsize=7, colors="tab:red")
        wl_ax.tick_params(axis="y", labelsize=7, colors="tab:blue")
        ax.set_xlabel("Time (s)", fontsize=7)
        ax.set_ylabel(f"{bl_name} (V)", fontsize=7, color="tab:red")
        wl_ax.set_ylabel(f"{wl_name} (V)", fontsize=7, color="tab:blue")

    fig.suptitle(
        "Mean waveform per dataset (across all sweeps; "
        "BL=red, left axis; WL=blue, right axis)",
        fontsize=12,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    _log(start_time, f"Saved average-waveform grid: {output_path}")
    return output_path


def plot_3d_write_first_n_samples_grid_from_folder(
    folder: Path,
    output_path: Path,
    dpi: int,
    n_samples: int = 100,
    downsample: int = 10,
) -> Path:
    """First-N-traces grid using only the write0-first sample subset.

    Mirrors :func:`plot_3d_first_n_samples_grid_from_folder` but selects the
    same per-write0-run "first" samples that feed the write-integral 3D plot.
    """
    start_time = perf_counter()
    _log(
        start_time,
        f"Building per-dataset write0-first first-{n_samples}-samples grid "
        f"plot from {folder}",
    )

    rows = _three_d_filtered_sorted_rows(folder, start_time)
    if not rows:
        raise ValueError(
            "No datasets matched the 3D filter for write first-N-samples grid."
        )

    effective_downsample = max(1, downsample)
    fig, axes = _make_dataset_grid_axes(len(rows))

    for ax, (file_path, _block_name, channel_entries, total_samples) in zip(axes, rows):
        wl_entry, bl_entry = _wl_bl_from_entries(channel_entries)
        if wl_entry is None or bl_entry is None:
            ax.set_visible(False)
            continue
        wl_name, wl_time, wl_matrix = wl_entry
        bl_name, bl_time, bl_matrix = bl_entry

        write0_first_indices = _operation_first_indices(total_samples, "write0")
        if not write0_first_indices:
            ax.set_visible(False)
            continue
        selected = write0_first_indices[:n_samples]

        wl_ax = ax.twinx()

        for sample_idx in selected:
            ax.plot(
                bl_time[::effective_downsample],
                bl_matrix[:, sample_idx][::effective_downsample],
                color="tab:red",
                alpha=0.2,
                linewidth=0.6,
            )
            wl_ax.plot(
                wl_time[::effective_downsample],
                wl_matrix[:, sample_idx][::effective_downsample],
                color="tab:blue",
                alpha=0.2,
                linewidth=0.6,
            )

        ax.set_title(
            f"{_dataset_display_name(file_path)[:50]} "
            f"({len(selected)} write0-first traces)",
            fontsize=7,
        )
        ax.grid(True, alpha=0.2)
        ax.tick_params(axis="x", labelsize=7)
        ax.tick_params(axis="y", labelsize=7, colors="tab:red")
        wl_ax.tick_params(axis="y", labelsize=7, colors="tab:blue")
        ax.set_xlabel("Time (s)", fontsize=7)
        ax.set_ylabel(f"{bl_name} (V)", fontsize=7, color="tab:red")
        wl_ax.set_ylabel(f"{wl_name} (V)", fontsize=7, color="tab:blue")

    fig.suptitle(
        f"First {n_samples} write0-first samples per dataset "
        "(BL=red, left axis; WL=blue, right axis)",
        fontsize=12,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    _log(
        start_time,
        f"Saved write0-first first-{n_samples}-samples grid: {output_path}",
    )
    return output_path


def plot_3d_write_average_waveform_grid_from_folder(
    folder: Path,
    output_path: Path,
    dpi: int,
    downsample: int = 10,
) -> Path:
    """Per-dataset average-waveform grid using only the write0-first samples.

    Plots the mean WL/BL waveform over the same write0-first sample subset
    that feeds the write-integral 3D plot.
    """
    start_time = perf_counter()
    _log(
        start_time,
        f"Building per-dataset write0-first average-waveform grid plot from {folder}",
    )

    rows = _three_d_filtered_sorted_rows(folder, start_time)
    if not rows:
        raise ValueError(
            "No datasets matched the 3D filter for write average-waveform grid."
        )

    effective_downsample = max(1, downsample)
    fig, axes = _make_dataset_grid_axes(len(rows))

    for ax, (file_path, _block_name, channel_entries, total_samples) in zip(axes, rows):
        wl_entry, bl_entry = _wl_bl_from_entries(channel_entries)
        if wl_entry is None or bl_entry is None:
            ax.set_visible(False)
            continue
        wl_name, wl_time, wl_matrix = wl_entry
        bl_name, bl_time, bl_matrix = bl_entry

        write0_first_indices = _operation_first_indices(total_samples, "write0")
        if not write0_first_indices:
            ax.set_visible(False)
            continue
        wl_mean = np.mean(wl_matrix[:, write0_first_indices], axis=1)
        bl_mean = np.mean(bl_matrix[:, write0_first_indices], axis=1)

        wl_ax = ax.twinx()

        ax.plot(
            bl_time[::effective_downsample],
            bl_mean[::effective_downsample],
            color="tab:red",
            linewidth=1.0,
            label=bl_name,
        )
        wl_ax.plot(
            wl_time[::effective_downsample],
            wl_mean[::effective_downsample],
            color="tab:blue",
            linewidth=1.0,
            label=wl_name,
        )

        ax.set_title(
            f"{_dataset_display_name(file_path)[:50]} "
            f"(mean of {len(write0_first_indices)} write0-first)",
            fontsize=7,
        )
        ax.grid(True, alpha=0.2)
        ax.tick_params(axis="x", labelsize=7)
        ax.tick_params(axis="y", labelsize=7, colors="tab:red")
        wl_ax.tick_params(axis="y", labelsize=7, colors="tab:blue")
        ax.set_xlabel("Time (s)", fontsize=7)
        ax.set_ylabel(f"{bl_name} (V)", fontsize=7, color="tab:red")
        wl_ax.set_ylabel(f"{wl_name} (V)", fontsize=7, color="tab:blue")

    fig.suptitle(
        "Mean write0-first waveform per dataset "
        "(BL=red, left axis; WL=blue, right axis)",
        fontsize=12,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    _log(start_time, f"Saved write0-first average-waveform grid: {output_path}")
    return output_path


def _compute_3d_metrics_per_dataset(
    rows: list[tuple[Path, str, list[tuple[str, np.ndarray, np.ndarray]], int]],
    start_time: float,
) -> list[dict[str, Any]]:
    """For each filtered row, extract WPU, Lacc, latency (ns) and write0 integral.

    Mirrors the per-row logic in :func:`plot_latency_integral_3d_from_folder`
    so 2D slices use the exact same numbers as the 3D scatter plots. Rows
    with any missing metric are skipped.
    """
    metrics: list[dict[str, Any]] = []
    for file_path, block_name, channel_entries, total_samples in rows:
        folder_label = _dataset_folder_label(file_path)
        parsed = _extract_wup_lacc(folder_label)
        if parsed is None:
            continue
        wup, lacc = parsed

        read1_means, _read1_count = _extract_read1_means_from_entries(
            channel_entries, total_samples, downsample=1
        )
        _t_wl_half, _t_bl_90, latency = _compute_latency_from_read1_means(read1_means)
        if latency is None:
            continue

        write0_means, write0_count = _operation_first_means(
            channel_entries, total_samples, "write0"
        )
        if write0_count == 0:
            continue
        _wl_data, bl_data = _wl_bl_from_means(write0_means)
        if bl_data is None:
            continue
        bl_time, bl_mean = bl_data
        integral_vus = _scaled_integral_vus(bl_time, bl_mean)
        if integral_vus is None:
            continue

        _t_wl_w0, _t_settle_w0, write0_latency = _compute_write0_latency_from_write0_means(
            write0_means
        )
        write0_latency_ns = (
            write0_latency * 1e9 if write0_latency is not None else None
        )

        metrics.append(
            {
                "file_path": file_path,
                "name": _dataset_display_name(file_path),
                "block_name": block_name,
                "wup": wup,
                "lacc": lacc,
                "latency_ns": latency * 1e9,
                "integral_vus": integral_vus,
                "write0_latency_ns": write0_latency_ns,
            }
        )
        _log(
            start_time,
            (
                f"{folder_label} | {block_name}: "
                f"WPU={wup:.0f} Lacc={lacc:.0f} "
                f"latency={latency * 1e9:.3f} ns "
                f"integral={integral_vus:.6f} V*us "
                + (
                    f"write0_latency={write0_latency_ns:.3f} ns"
                    if write0_latency_ns is not None
                    else "write0_latency=unavailable"
                )
            ),
        )
    return metrics


def _plot_2d_slice_panel(
    ax: Any,
    points: list[tuple[float, float]],
    x_label: str,
    y_label: str,
    title: str,
    color: str,
) -> None:
    if not points:
        ax.set_title(f"{title}\n(no datasets)")
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.grid(True, alpha=0.2)
        return
    points_sorted = sorted(points, key=lambda p: p[0])
    xs = [p[0] for p in points_sorted]
    ys = [p[1] for p in points_sorted]
    ax.scatter(xs, ys, color=color, s=30, zorder=3)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.grid(True, alpha=0.2)


def plot_2d_slices_from_folder(
    folder: Path,
    latency_output_path: Path,
    integral_output_path: Path,
    dpi: int,
    fixed_wpu: float = 130.0,
    fixed_lacc: float = 50.0,
    write0_latency_output_path: Path | None = None,
) -> tuple[Path, Path, Path | None]:
    """Generate 2D slices through the latency-3D and integral-3D scatter plots.

    Each output is a single image with two subplots:
      * Lacc sweep at ``fixed_wpu``
      * WPU sweep at ``fixed_lacc``

    When ``write0_latency_output_path`` is provided, an additional figure with
    matching slices for the write0 latency metric is saved to that path.
    """
    start_time = perf_counter()
    _log(start_time, f"Building 2D slice plots from {folder}")

    rows = _three_d_filtered_sorted_rows(folder, start_time)
    if not rows:
        raise ValueError("No datasets matched the 3D filter for 2D slice plots.")
    metrics = _compute_3d_metrics_per_dataset(rows, start_time)
    if not metrics:
        raise ValueError("No usable datasets for 2D slices (missing latency/integral).")

    lacc_slice = [m for m in metrics if m["wup"] == fixed_wpu]
    wpu_slice = [m for m in metrics if m["lacc"] == fixed_lacc]

    print(
        f"\n=== 2D slice points: Lacc-sweep@WPU={fixed_wpu:g} "
        f"({len(lacc_slice)} pts), WPU-sweep@Lacc={fixed_lacc:g} "
        f"({len(wpu_slice)} pts) ==="
    )
    for m in sorted(lacc_slice, key=lambda d: d["lacc"]):
        w0 = m.get("write0_latency_ns")
        w0_str = f"{w0:.3f} ns" if w0 is not None else "n/a"
        print(
            f"  Lacc-sweep | Lacc={m['lacc']:.0f}  "
            f"latency={m['latency_ns']:.3f} ns  "
            f"integral={m['integral_vus']:.6f} V*us  "
            f"write0_latency={w0_str}  | {m['name']}"
        )
    for m in sorted(wpu_slice, key=lambda d: d["wup"]):
        w0 = m.get("write0_latency_ns")
        w0_str = f"{w0:.3f} ns" if w0 is not None else "n/a"
        print(
            f"  WPU-sweep  | WPU={m['wup']:.0f}   "
            f"latency={m['latency_ns']:.3f} ns  "
            f"integral={m['integral_vus']:.6f} V*us  "
            f"write0_latency={w0_str}  | {m['name']}"
        )
    print(flush=True)

    # Latency slices
    fig_lat, axes_lat = plt.subplots(1, 2, figsize=(12, 4.5))
    _plot_2d_slice_panel(
        axes_lat[0],
        [(m["lacc"], m["latency_ns"]) for m in lacc_slice],
        x_label="Lacc",
        y_label="Read Latency (ns)",
        title=f"Read Latency vs Lacc (WPU={fixed_wpu:g})",
        color="tab:blue",
    )
    _plot_2d_slice_panel(
        axes_lat[1],
        [(m["wup"], m["latency_ns"]) for m in wpu_slice],
        x_label="WPU",
        y_label="Read Latency (ns)",
        title=f"Read Latency vs WPU (Lacc={fixed_lacc:g})",
        color="tab:blue",
    )
    fig_lat.suptitle("2D slices of Read-Latency 3D plot", fontsize=12)
    latency_output_path.parent.mkdir(parents=True, exist_ok=True)
    fig_lat.tight_layout(rect=(0, 0, 1, 0.95))
    fig_lat.savefig(latency_output_path, dpi=dpi)
    plt.close(fig_lat)
    _log(start_time, f"Saved latency 2D slice figure: {latency_output_path}")

    # Integral slices
    fig_int, axes_int = plt.subplots(1, 2, figsize=(12, 4.5))
    _plot_2d_slice_panel(
        axes_int[0],
        [(m["lacc"], m["integral_vus"]) for m in lacc_slice],
        x_label="Lacc",
        y_label="Energy (pJ)",
        title=f"Energy vs Lacc (WPU={fixed_wpu:g})",
        color="tab:red",
    )
    _plot_2d_slice_panel(
        axes_int[1],
        [(m["wup"], m["integral_vus"]) for m in wpu_slice],
        x_label="WPU",
        y_label="Energy (pJ)",
        title=f"Energy vs WPU (Lacc={fixed_lacc:g})",
        color="tab:red",
    )
    fig_int.suptitle("2D slices of Write-Integral 3D plot", fontsize=12)
    integral_output_path.parent.mkdir(parents=True, exist_ok=True)
    fig_int.tight_layout(rect=(0, 0, 1, 0.95))
    fig_int.savefig(integral_output_path, dpi=dpi)
    plt.close(fig_int)
    _log(start_time, f"Saved integral 2D slice figure: {integral_output_path}")

    write0_saved: Path | None = None
    if write0_latency_output_path is not None:
        lacc_w0_pts = [
            (m["lacc"], m["write0_latency_ns"])
            for m in lacc_slice
            if m.get("write0_latency_ns") is not None
        ]
        wpu_w0_pts = [
            (m["wup"], m["write0_latency_ns"])
            for m in wpu_slice
            if m.get("write0_latency_ns") is not None
        ]

        fig_w0, axes_w0 = plt.subplots(1, 2, figsize=(12, 4.5))
        _plot_2d_slice_panel(
            axes_w0[0],
            lacc_w0_pts,
            x_label="Lacc",
            y_label="Write0 Latency (ns)",
            title=f"Write0 Latency vs Lacc (WPU={fixed_wpu:g})",
            color="tab:orange",
        )
        _plot_2d_slice_panel(
            axes_w0[1],
            wpu_w0_pts,
            x_label="WPU",
            y_label="Write0 Latency (ns)",
            title=f"Write0 Latency vs WPU (Lacc={fixed_lacc:g})",
            color="tab:orange",
        )
        fig_w0.suptitle("2D slices of Write0-Latency 3D plot", fontsize=12)
        write0_latency_output_path.parent.mkdir(parents=True, exist_ok=True)
        fig_w0.tight_layout(rect=(0, 0, 1, 0.95))
        fig_w0.savefig(write0_latency_output_path, dpi=dpi)
        plt.close(fig_w0)
        write0_saved = write0_latency_output_path
        _log(
            start_time,
            f"Saved write0-latency 2D slice figure: {write0_latency_output_path}",
        )

    return latency_output_path, integral_output_path, write0_saved


def _find_dc_seq_block(payload: dict) -> dict | None:
    """Locate the DC-sweep block (``allCurrents``/``allVoltages``) in payload.

    The DC data is stored under either ``FinalResults_001/<mode>/SampleDCSeq/self``
    (for ``SampleSRAM`` runs that include "+ DC") or directly under
    ``FinalResults_001/SampleDCSeq/self`` (standalone DC tests). This walks the
    tree looking for the inner dict containing ``allCurrents``/``allVoltages``.
    """
    def _walk(node: Any) -> dict | None:
        if isinstance(node, dict):
            if (
                "allCurrents" in node
                and "allVoltages" in node
                and "ChannelNames" in node
            ):
                return node
            for value in node.values():
                found = _walk(value)
                if found is not None:
                    return found
        elif isinstance(node, list):
            for value in node:
                found = _walk(value)
                if found is not None:
                    return found
        return None

    final_results = payload.get("FinalResults_001")
    if not isinstance(final_results, dict):
        return None
    return _walk(final_results)


def _compute_static_power_from_payload(
    payload: dict, hold_voltage_tol: float = 0.05
) -> tuple[float, float, float, int] | None:
    """Return (V_VDD, I_VDD, P_static, n_samples) averaged over hold (WL=0) samples.

    Static power is defined here as the average ``V_VDD * I_VDD`` over the DC
    sweep samples where ``V_WL`` is held at 0 V (no row access, just inverter
    leakage). Returns ``None`` when the block, channels, or hold samples are
    missing.
    """
    block = _find_dc_seq_block(payload)
    if block is None:
        return None

    channel_names = [str(name) for name in block.get("ChannelNames", [])]
    voltages = np.asarray(block.get("allVoltages", []), dtype=float)
    currents = np.asarray(block.get("allCurrents", []), dtype=float)
    if voltages.ndim != 2 or currents.ndim != 2:
        return None
    if voltages.shape != currents.shape:
        return None
    if "WL" not in channel_names or "VDD" not in channel_names:
        return None

    wl_idx = channel_names.index("WL")
    vdd_idx = channel_names.index("VDD")

    hold_mask = np.isclose(voltages[:, wl_idx], 0.0, atol=hold_voltage_tol)
    if not np.any(hold_mask):
        return None

    v_vdd = voltages[hold_mask, vdd_idx]
    i_vdd = currents[hold_mask, vdd_idx]

    finite_mask = np.isfinite(v_vdd) & np.isfinite(i_vdd)
    if not np.any(finite_mask):
        return None

    v_vdd = v_vdd[finite_mask]
    i_vdd = i_vdd[finite_mask]
    p_static = float(np.mean(v_vdd * i_vdd))
    return float(np.mean(v_vdd)), float(np.mean(i_vdd)), p_static, int(v_vdd.size)


def _collect_static_power_points_for_3d(
    folder: Path, start_time: float
) -> list[dict[str, Any]]:
    """Walk ``folder`` and return static-power records for the 3D-plot dataset.

    The dataset selection mirrors the 3D-latency / write-integral pipeline:
    ``_three_d_filtered_sorted_rows`` enforces ``_is_dataset_in_3d_range``
    (date / sequence window, excluded runs) plus
    ``_include_dataset_for_latency`` (VDD 3V, 601 oscilloscope samples). For
    each accepted file the DC block is loaded and ``mean(V_VDD * I_VDD)`` over
    ``V_WL=0`` samples is appended to the record list.

    Each record exposes ``wup``, ``lacc``, ``lacc_suffix``, ``vdd``, ``v_vdd``,
    ``i_vdd``, ``p_static``, ``hold_samples``, ``folder_label``, ``run_name``,
    and ``file_path``.
    """
    records: list[dict[str, Any]] = []
    rows = _three_d_filtered_sorted_rows(folder, start_time)
    for file_path, _block_name, _channel_entries, _total_samples in rows:
        folder_label = _dataset_folder_label(file_path)
        wup_lacc_match = re.search(r"SRAM_Wup(\d+)_Lacc(\d+)(_\w+)?", folder_label)
        if wup_lacc_match is None:
            continue
        wup = float(wup_lacc_match.group(1))
        lacc = float(wup_lacc_match.group(2))
        lacc_suffix = wup_lacc_match.group(3) or ""

        vdd_value = _extract_vdd_from_path(file_path)
        if vdd_value is None:
            continue

        try:
            payload = _load_measurement_payload(file_path)
        except Exception as exc:
            _log(start_time, f"Skipping {file_path}: load failed ({exc}).")
            continue

        result = _compute_static_power_from_payload(payload)
        if result is None:
            _log(start_time, f"Skipping {file_path}: no DC hold samples.")
            continue
        v_vdd, i_vdd, p_static, n_samples = result

        records.append({
            "wup": wup,
            "lacc": lacc,
            "lacc_suffix": lacc_suffix,
            "vdd": vdd_value,
            "v_vdd": v_vdd,
            "i_vdd": i_vdd,
            "p_static": p_static,
            "hold_samples": n_samples,
            "folder_label": folder_label,
            "run_name": file_path.parent.name,
            "file_path": file_path,
        })
    return records


def plot_static_power_summary(
    folder: Path,
    output_path: Path,
    dpi: int,
    fixed_lacc: float = 50.0,
    fixed_wup: float = 130.0,
) -> Path:
    """Build a 2-panel static-power summary using the 3D-plot dataset.

    Dataset selection mirrors the 3D latency / write-integral plots: only
    runs that pass ``_is_dataset_in_3d_range`` and ``_include_dataset_for_latency``
    contribute (i.e., the WPU/Lacc sweep block at VDD=3V with 601 oscilloscope
    samples). The two panels then slice that block:

    - Panel A: Static power vs WPU at Lacc=``fixed_lacc``
    - Panel B: Static power vs Lacc at WPU=``fixed_wup``

    Static power is ``mean(V_VDD * I_VDD)`` over the DC-sweep samples where
    ``V_WL = 0`` (cell hold, no row access). Repeated runs at the same x-value
    are averaged; per-run values are overlaid as faint scatter when present.
    """
    start_time = perf_counter()
    _log(start_time, f"Building static-power summary from {folder}")

    records = _collect_static_power_points_for_3d(folder, start_time)
    if not records:
        raise ValueError(
            f"No 3D-filter datasets with a DC block found under {folder}."
        )

    print(f"\n=== Static-power records ({len(records)} entries, 3D filter) ===")
    print(
        f"{'WPU':>6} {'Lacc':>6} {'suffix':>8} {'VDD':>6} {'V_VDD':>8} "
        f"{'I_VDD (nA)':>11} {'P_static (nW)':>14} {'N':>4}  dataset"
    )
    for rec in sorted(records, key=lambda r: (r["wup"], r["lacc"], r["vdd"])):
        print(
            f"{rec['wup']:6.1f} {rec['lacc']:6.1f} {rec['lacc_suffix']:>8} "
            f"{rec['vdd']:6.2f} {rec['v_vdd']:8.3f} "
            f"{rec['i_vdd']*1e9:11.3f} {rec['p_static']*1e9:14.3f} "
            f"{rec['hold_samples']:4d}  {rec['folder_label']} | {rec['run_name']}"
        )
    print("=== End static-power records ===\n")

    wup_records = sorted(
        (r for r in records if r["lacc"] == fixed_lacc),
        key=lambda r: r["wup"],
    )
    lacc_records = sorted(
        (r for r in records if r["wup"] == fixed_wup),
        key=lambda r: r["lacc"],
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax_wup, ax_lacc = axes

    def _plot_panel(
        ax: Any,
        recs: list[dict[str, Any]],
        x_key: str,
        x_label: str,
        title: str,
        color: str,
    ) -> None:
        if not recs:
            ax.text(
                0.5,
                0.5,
                "no data",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=10,
                color="gray",
            )
            ax.set_title(title)
            ax.set_xlabel(x_label)
            ax.set_ylabel("Static Power (nW)")
            return
        xs = [r[x_key] for r in recs]
        ys = [r["p_static"] * 1e9 for r in recs]
        ax.scatter(xs, ys, color=color, s=35, zorder=3)
        ax.set_xlabel(x_label)
        ax.set_ylabel("Static Power (nW)")
        ax.set_title(title)
        ax.grid(True, alpha=0.25)

    _plot_panel(
        ax_wup,
        wup_records,
        "wup",
        "WPU (μm)",
        f"Static Power vs WPU (Lacc={fixed_lacc:g}μm)",
        color="tab:blue",
    )
    _plot_panel(
        ax_lacc,
        lacc_records,
        "lacc",
        "Lacc (μm)",
        f"Static Power vs Lacc (WPU={fixed_wup:g}μm)",
        color="tab:green",
    )

    fig.suptitle(
        "SRAM Static (Hold) Power from DC measurements: "
        r"$P_{static} = \langle V_{VDD}\,I_{VDD}\rangle$ over $V_{WL}=0$ samples"
        "  (same datasets as 3D latency plot)",
        fontsize=11,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    _log(start_time, f"Saved static-power summary figure: {output_path}")
    return output_path


def plot_vdd_vs_latency_and_integral(
    folder: Path,
    latency_output_path: Path,
    integral_output_path: Path,
    dpi: int,
    write0_latency_output_path: Path | None = None,
) -> tuple[Path, Path, Path | None]:
    start_time = perf_counter()
    _log(start_time, f"Building VDD comparison plots from {folder}")

    junk_folder = BASE_DIR / "junk"
    junk_folder.mkdir(parents=True, exist_ok=True)

    latency_points: list[tuple[float, float, str]] = []
    integral_points: list[tuple[float, float, str]] = []
    write0_latency_points: list[tuple[float, float, str]] = []

    candidate_entries: list[tuple[int, Path]] = []
    for file_path in _enumerate_mat_files(folder):
        run_name = file_path.parent.name
        if "+ DC" not in run_name:
            _log(start_time, f"Skipping {file_path}: run name lacks '+ DC' marker.")
            continue
        ts_match = re.search(r"Run\d+_\d+_\d+_(\d+)_", run_name)
        if ts_match is None:
            _log(
                start_time,
                f"Skipping {file_path}: unable to parse timestamp from run name.",
            )
            continue
        candidate_entries.append((int(ts_match.group(1)), file_path))

    if not candidate_entries:
        raise ValueError(
            "No valid VDD datasets found (no '+ DC' runs with a parseable timestamp)."
        )

    for entry in candidate_entries:
        _log(start_time, f"Candidate entry: {entry}")
    candidate_entries.sort(key=lambda item: item[0])
    half_start = len(candidate_entries) // 2
    selected_entries = candidate_entries[half_start:-2] + [candidate_entries[0]] + [candidate_entries[-1]]
    _log(
        start_time,
        (
            f"Found {len(candidate_entries)} '+ DC' runs; sorted by timestamp and "
            f"keeping the second half ({len(selected_entries)} runs, "
            f"timestamps {selected_entries[0][0]}..{selected_entries[-1][0]})."
        ),
    )

    for _ts, file_path in selected_entries:
        try:
            block_name, channel_entries, total_samples = _extract_channel_entries_from_file(
                file_path
            )
            if total_samples <= 1:
                continue

            vdd = _extract_vdd_from_path(file_path)
            if vdd is None:
                _log(start_time, f"Skipping {file_path}: unable to parse VDD value.")
                continue

            read1_means, _read1_count = _extract_read1_means_from_entries(
                channel_entries, total_samples, downsample=1
            )
            _t_wl_half, _t_bl_90, latency = _compute_latency_from_read1_means(read1_means)
            if latency is None:
                continue
            latency_ns = latency * 1e9

            write0_means, write0_count = _operation_first_means(
                channel_entries, total_samples, "write0"
            )
            if write0_count == 0:
                continue
            _wl_data, bl_data = _wl_bl_from_means(write0_means)
            if bl_data is None:
                continue
            bl_time, bl_mean = bl_data
            integral_vus = _scaled_integral_vus(bl_time, bl_mean)
            if integral_vus is None:
                continue

            _t_wl_w0, _t_settle_w0, write0_latency = (
                _compute_write0_latency_from_write0_means(write0_means)
            )
            write0_latency_ns = (
                write0_latency * 1e9 if write0_latency is not None else None
            )

            folder_label = _dataset_folder_label(file_path)
            dataset_name = f"{folder_label} | {file_path.parent.name} | {block_name}"

            latency_points.append((vdd, latency_ns, dataset_name))
            integral_points.append((vdd, integral_vus, dataset_name))
            if write0_latency_ns is not None:
                write0_latency_points.append((vdd, write0_latency_ns, dataset_name))

            # try:
            #     safe_name = _sanitize_for_filename(
            #         f"{folder_label}__{file_path.parent.name}"
            #     )
            #     dataset_junk_folder = junk_folder / safe_name
            #     dataset_junk_folder.mkdir(parents=True, exist_ok=True)
            #     junk_outputs = plot_oscilloscope_channels(
            #         measurement_file=file_path,
            #         output_path=dataset_junk_folder / f"{safe_name}.png",
            #         downsample=1,
            #         dpi=dpi,
            #         use_tight_layout=True,
            #         show_grid=True,
            #         line_width=1.0,
            #         max_samples=50,
            #     )
            #     for saved_junk in junk_outputs:
            #         _log(start_time, f"Saved per-sample junk plot: {saved_junk}")
            # except Exception as junk_exc:
            #     _log(
            #         start_time,
            #         f"Failed to save per-sample plots for {file_path}: {junk_exc}",
            #     )

            _log(
                start_time,
                (
                    f"{file_path.parent.name} | {block_name}: "
                    f"VDD={vdd:.2f}V latency={latency_ns:.3f}ns "
                    f"write0_integral={integral_vus:.6f}V*us "
                    + (
                        f"write0_latency={write0_latency_ns:.3f}ns"
                        if write0_latency_ns is not None
                        else "write0_latency=unavailable"
                    )
                ),
            )
        except Exception as exc:
            _log(start_time, f"Skipping {file_path}: {exc}")

    if not latency_points or not integral_points:
        raise ValueError("No valid VDD datasets found for latency/integral comparison.")

    print(f"\n=== Raw data from plot_vdd_vs_latency_and_integral ({folder.name}) ===")
    print(f"latency_points ({len(latency_points)} entries) [VDD (V), latency (ns), dataset]:")
    for vdd, latency_ns, dataset_name in sorted(latency_points, key=lambda p: (p[0], p[2])):
        print(f"  VDD={vdd:.4f}  latency={latency_ns:.6f} ns  dataset={dataset_name}")
    print(f"integral_points ({len(integral_points)} entries) [VDD (V), integral (V*us), dataset]:")
    for vdd, integral_vus, dataset_name in sorted(integral_points, key=lambda p: (p[0], p[2])):
        print(f"  VDD={vdd:.4f}  integral={integral_vus:.6f} V*us  dataset={dataset_name}")
    print(
        f"write0_latency_points ({len(write0_latency_points)} entries) "
        "[VDD (V), write0 latency (ns), dataset]:"
    )
    for vdd, w0_ns, dataset_name in sorted(write0_latency_points, key=lambda p: (p[0], p[2])):
        print(f"  VDD={vdd:.4f}  write0_latency={w0_ns:.6f} ns  dataset={dataset_name}")
    print("=== End raw data ===\n")

    def _plot_metric(
        points: list[tuple[float, float, str]],
        output_path: Path,
        y_label: str,
        title: str,
        color: str,
    ) -> Path:
        # Plot raw run-level data directly (no outlier filtering).
        xs = np.asarray([p[0] for p in points], dtype=float)
        ys = np.asarray([p[1] for p in points], dtype=float)
        order = np.argsort(xs)
        xs_sorted = xs[order]
        ys_sorted = ys[order]

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.scatter(xs_sorted, ys_sorted, color=color, alpha=0.85, s=35, label="Sample")

        ax.set_xlabel("VDD (V)")
        ax.set_ylabel(y_label)
        ax.grid(True, alpha=0.25)
        ax.set_title(title)
        ax.legend(loc="best")
        _save_figure(fig, output_path, dpi, tight_layout=True)
        return output_path

    latency_title = f"VDD vs Read Latency ({folder.name})"
    integral_title = f"VDD vs Write Energy ({folder.name})"
    latency_saved = _plot_metric(
        latency_points,
        latency_output_path,
        "Read Latency (ns)",
        latency_title,
        color="tab:blue",
    )
    integral_saved = _plot_metric(
        integral_points,
        integral_output_path,
        "Energy (pJ)",
        integral_title,
        color="tab:orange",
    )
    write0_latency_saved: Path | None = None
    if write0_latency_output_path is not None:
        if not write0_latency_points:
            _log(
                start_time,
                "Skipping VDD vs write0 latency plot: no usable points.",
            )
        else:
            write0_latency_saved = _plot_metric(
                write0_latency_points,
                write0_latency_output_path,
                "Write0 Latency (ns)",
                f"VDD vs Write0 Latency ({folder.name})",
                color="tab:green",
            )
    _log(
        start_time,
        f"Saved VDD comparison plots: {latency_saved}, {integral_saved}"
        + (f", {write0_latency_saved}" if write0_latency_saved is not None else ""),
    )
    return latency_saved, integral_saved, write0_latency_saved


def plot_combined_read1_averages(
    folder: Path,
    output_path: Path,
    downsample: int,
    dpi: int,
    use_tight_layout: bool,
    show_grid: bool,
    line_width: float,
) -> Path:
    start_time = perf_counter()
    _log(start_time, f"Building combined read1 averages from {folder}")
    dataset_rows: list[tuple[str, dict[str, tuple[np.ndarray, np.ndarray]], int]] = []

    for file_path, block_name, channel_entries, total_samples in _iter_filtered_datasets(
        folder, start_time
    ):
        read1_means, read1_count = _extract_read1_means_from_entries(
            channel_entries, total_samples, downsample
        )
        folder_label = _dataset_folder_label(file_path)
        row_label = f"{folder_label} | {file_path.parent.name} | {block_name}"
        dataset_rows.append((row_label, read1_means, read1_count))

    if not dataset_rows:
        raise ValueError("No valid datasets found for combined read1 plotting.")

    _log(start_time, f"Rendering combined figure for {len(dataset_rows)} datasets.")
    fig_height = max(2.2 * len(dataset_rows), 5.0)
    fig, axes = plt.subplots(
        nrows=len(dataset_rows),
        ncols=1,
        figsize=(14, fig_height),
        sharex=False,
        squeeze=False,
    )
    axes_flat = axes[:, 0]

    for idx, (row_label, read1_means, read1_count) in enumerate(dataset_rows):
        ax = axes_flat[idx]
        bl_ax = ax.twinx()
        for channel_name, (time_vec, waveform) in read1_means.items():
            if channel_name.upper() == "BL":
                bl_ax.plot(
                    time_vec,
                    waveform,
                    label="BL mean (read1)",
                    linewidth=max(1.0, line_width),
                    color="tab:red",
                )
            else:
                ax.plot(
                    time_vec,
                    waveform,
                    label=f"{channel_name} mean (read1)",
                    linewidth=max(1.0, line_width),
                )

        ax.set_ylabel("Voltage (V)")
        bl_ax.set_ylabel("BL (V)")
        ax.set_xlim(0.0, READ_WINDOW_S)
        if show_grid:
            ax.grid(True, alpha=0.25)

        t_wl_half, t_bl_90, latency = _compute_latency_from_read1_means(read1_means)
        if latency is not None:
            ax.axvline(t_wl_half, color="tab:green", linestyle="--", linewidth=0.8)
            ax.axvline(t_bl_90, color="tab:purple", linestyle="--", linewidth=0.8)
            latency_ns = latency * 1e9
            ax.set_title(
                f"{row_label[:-50]} | read1 mean over {read1_count} samples | latency={latency_ns:.3f} ns"
            )
            _log(start_time, f"{row_label}: latency={latency_ns:.3f} ns")
        else:
            ax.set_title(
                f"{row_label} | read1 mean over {read1_count} samples | latency=unavailable"
            )
            _log(start_time, f"{row_label}: latency unavailable")

        if idx == 0:
            lines_main, labels_main = ax.get_legend_handles_labels()
            lines_bl, labels_bl = bl_ax.get_legend_handles_labels()
            ax.legend(lines_main + lines_bl, labels_main + labels_bl, loc="upper right")

    axes_flat[-1].set_xlabel("Time (s)")
    if use_tight_layout:
        fig.tight_layout()
    else:
        fig.subplots_adjust(left=0.08, right=0.9, top=0.98, bottom=0.05, hspace=0.35)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    _log(start_time, f"Saved combined read1 figure: {output_path}")
    return output_path


def plot_latency_3d_from_folder(
    folder: Path,
    output_path: Path,
    downsample: int,
    dpi: int,
    gif_output_path: Path | None = None,
) -> Path:
    start_time = perf_counter()
    _log(start_time, f"Building 3D latency plot from {folder}")

    _print_sorted_dataset_listing(
        folder, "3D latency plot", file_filter=_is_dataset_in_3d_range
    )

    wup_vals: list[float] = []
    lacc_vals: list[float] = []
    latency_ns_vals: list[float] = []

    rows = sorted(
        _iter_filtered_datasets(
            folder, start_time, file_filter=_is_dataset_in_3d_range
        ),
        key=lambda row: _dataset_timestamp_key(row[0]),
    )

    for file_path, block_name, channel_entries, total_samples in rows:
        read1_means, _read1_count = _extract_read1_means_from_entries(
            channel_entries, total_samples, downsample
        )
        folder_label = _dataset_folder_label(file_path)
        parsed = _extract_wup_lacc(folder_label)
        if parsed is None:
            _log(start_time, f"Skipping {file_path}: failed to parse Wup/Lacc.")
            continue

        _t_wl_half, _t_bl_90, latency = _compute_latency_from_read1_means(read1_means)
        if latency is None:
            _log(start_time, f"Skipping {file_path}: latency unavailable.")
            continue

        wup, lacc = parsed
        wup_vals.append(wup)
        lacc_vals.append(lacc)
        latency_ns_vals.append(latency * 1e9)
        _log(start_time, f"{folder_label} | {block_name}: latency={latency * 1e9:.3f} ns")

    if not latency_ns_vals:
        raise ValueError("No valid datasets found for 3D latency plot.")

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        wup_vals,
        lacc_vals,
        latency_ns_vals,
        color="tab:blue",
        s=40,
        depthshade=True,
    )

    ax.set_title("Read Latency vs WPU and Lacc (VDD 3V, 601 samples)")
    ax.set_xlabel("WPU")
    ax.set_ylabel("Lacc")
    ax.set_zlabel("Read Latency (ns)")

    _save_3d_plot_with_optional_gif(
        fig,
        ax,
        output_path,
        dpi,
        gif_output_path,
        start_time,
        "latency",
    )
    plt.close(fig)
    _log(start_time, f"Saved 3D latency figure: {output_path}")
    return output_path


def plot_write0_latency_3d_from_folder(
    folder: Path,
    output_path: Path,
    dpi: int,
    gif_output_path: Path | None = None,
) -> Path:
    """3D scatter of write0 latency over the WPU/Lacc sweep block.

    Mirrors :func:`plot_latency_3d_from_folder` but uses
    :func:`_compute_write0_latency_from_write0_means` on the write0-first
    averaged WL/BL waveforms.
    """
    start_time = perf_counter()
    _log(start_time, f"Building 3D write0-latency plot from {folder}")

    _print_sorted_dataset_listing(
        folder, "3D write0-latency plot", file_filter=_is_dataset_in_3d_range
    )

    wup_vals: list[float] = []
    lacc_vals: list[float] = []
    write0_latency_ns_vals: list[float] = []

    rows = sorted(
        _iter_filtered_datasets(
            folder, start_time, file_filter=_is_dataset_in_3d_range
        ),
        key=lambda row: _dataset_timestamp_key(row[0]),
    )

    for file_path, block_name, channel_entries, total_samples in rows:
        folder_label = _dataset_folder_label(file_path)
        parsed = _extract_wup_lacc(folder_label)
        if parsed is None:
            _log(start_time, f"Skipping {file_path}: failed to parse Wup/Lacc.")
            continue

        write0_means, write0_count = _operation_first_means(
            channel_entries, total_samples, "write0"
        )
        if write0_count == 0:
            _log(start_time, f"Skipping {file_path}: no write0-first samples.")
            continue

        _t_wl, _t_settle, write0_latency = _compute_write0_latency_from_write0_means(
            write0_means
        )
        if write0_latency is None:
            _log(start_time, f"Skipping {file_path}: write0 latency unavailable.")
            continue

        wup, lacc = parsed
        wup_vals.append(wup)
        lacc_vals.append(lacc)
        write0_latency_ns_vals.append(write0_latency * 1e9)
        _log(
            start_time,
            (
                f"{folder_label} | {block_name}: "
                f"write0 latency={write0_latency * 1e9:.3f} ns"
            ),
        )

    if not write0_latency_ns_vals:
        raise ValueError("No valid datasets found for 3D write0-latency plot.")

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        wup_vals,
        lacc_vals,
        write0_latency_ns_vals,
        color="tab:orange",
        s=40,
        depthshade=True,
    )

    ax.set_title("Write0 Latency vs WPU and Lacc (VDD 3V, 601 samples)")
    ax.set_xlabel("WPU")
    ax.set_ylabel("Lacc")
    ax.set_zlabel("Write0 Latency (ns)")

    _save_3d_plot_with_optional_gif(
        fig,
        ax,
        output_path,
        dpi,
        gif_output_path,
        start_time,
        "write0-latency",
    )
    plt.close(fig)
    _log(start_time, f"Saved 3D write0-latency figure: {output_path}")
    return output_path


def plot_oscilloscope_channels(
    measurement_file: Path,
    output_path: Path,
    downsample: int,
    dpi: int,
    use_tight_layout: bool,
    show_grid: bool,
    line_width: float,
    max_samples: int | None = None,
) -> list[Path]:
    start_time = perf_counter()
    _log(start_time, "Starting plot generation.")
    block_name, channel_entries, total_samples = _extract_channel_entries_from_file(
        measurement_file
    )
    _log(start_time, f"Loaded scope block: {block_name}")
    _log(start_time, f"Total samples found: {total_samples}")
    if max_samples is not None and max_samples > 0 and max_samples < total_samples:
        _log(
            start_time,
            f"Capping plotted samples to first {max_samples} of {total_samples}.",
        )

    bl_entry = next((entry for entry in channel_entries if entry[0].upper() == "BL"), None)
    bl_min: float | None = None
    bl_max: float | None = None
    if bl_entry is not None:
        _, _, bl_matrix = bl_entry
        bl_min = float(np.min(bl_matrix))
        bl_max = float(np.max(bl_matrix))
        _log(start_time, f"Computed BL limits: min={bl_min:.6g}, max={bl_max:.6g}")

    grouped_indices, unassigned_samples = _group_samples_by_pattern(total_samples)
    if max_samples is not None and max_samples > 0:
        grouped_indices = {
            name: [idx for idx in indices if idx < max_samples]
            for name, indices in grouped_indices.items()
        }
    _log(
        start_time,
        (
            "Pattern grouping counts: "
            + ", ".join(f"{k}={len(v)}" for k, v in grouped_indices.items())
        ),
    )
    if unassigned_samples:
        _log(
            start_time,
            (
                f"Warning: {len(unassigned_samples)} samples do not fit the provided "
                "pattern and will be skipped."
            ),
        )

    effective_downsample = max(1, downsample)
    _log(
        start_time,
        (
            "Rendering config: 4 grouped plots, "
            f"downsample={effective_downsample}, dpi={dpi}, tight_layout={use_tight_layout}"
        ),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    plotted_total = 0
    unsorted_upper = total_samples
    if max_samples is not None and max_samples > 0:
        unsorted_upper = min(total_samples, max_samples)
    unsorted_indices = list(range(1, unsorted_upper))
    plotted_expected = sum(len(v) for v in grouped_indices.values()) + len(
        unsorted_indices
    )

    def render_plot(
        sample_indices: list[int],
        title: str,
        output_file: Path,
        label: str,
    ) -> None:
        nonlocal plotted_total
        plot_samples = len(sample_indices)
        if plot_samples == 0:
            _log(start_time, f"Skipping {label}: no samples in group.")
            return

        fig_height = max(1.9 * plot_samples, 4.0)
        _log(start_time, f"Creating plot for {label} with {plot_samples} subplots.")
        fig, axes = plt.subplots(
            nrows=plot_samples,
            ncols=1,
            figsize=(12, fig_height),
            sharex=True,
            squeeze=False,
        )
        axes_flat = axes[:, 0]

        for local_idx, sample_idx in enumerate(sample_indices):
            ax = axes_flat[local_idx]
            sample_bl_ax = ax.twinx()

            for channel_name, time_vector, waveform_matrix in channel_entries:
                ds_time = time_vector[::effective_downsample]
                ds_waveform = waveform_matrix[:, sample_idx][::effective_downsample]
                if channel_name.upper() == "BL":
                    sample_bl_ax.plot(
                        ds_time,
                        ds_waveform,
                        label="BL",
                        linewidth=line_width,
                        color="tab:red",
                        rasterized=True,
                    )
                else:
                    ax.plot(
                        ds_time,
                        ds_waveform,
                        label=channel_name,
                        linewidth=line_width,
                        rasterized=True,
                    )

            if bl_min is not None and bl_max is not None:
                if np.isclose(bl_min, bl_max):
                    margin = max(abs(bl_min) * 0.05, 1e-9)
                    sample_bl_ax.set_ylim(bl_min - margin, bl_max + margin)
                else:
                    sample_bl_ax.set_ylim(bl_min, bl_max)

            ax.set_ylabel(f"S{sample_idx} V")
            sample_bl_ax.set_ylabel("BL")
            if show_grid:
                ax.grid(True, alpha=0.25)

            if local_idx == 0:
                lines_main, labels_main = ax.get_legend_handles_labels()
                lines_bl, labels_bl = sample_bl_ax.get_legend_handles_labels()
                ax.legend(lines_main + lines_bl, labels_main + labels_bl, loc="upper right")

            plotted_total += 1
            if (
                plotted_total == 1
                or plotted_total % 50 == 0
                or plotted_total == plotted_expected
            ):
                _log(start_time, f"Plotted sample {plotted_total}/{plotted_expected}")

        axes_flat[0].set_title(title)
        axes_flat[-1].set_xlabel("Time (s)")

        if use_tight_layout:
            _log(start_time, f"Applying tight layout on {label} plot...")
            fig.tight_layout()
        else:
            fig.subplots_adjust(
                left=0.07, right=0.9, top=0.96, bottom=0.05, hspace=0.2
            )

        _log(start_time, f"Saving {label} plot to {output_file} ...")
        fig.savefig(output_file, dpi=dpi)
        plt.close(fig)
        saved_paths.append(output_file)

    for group_name in ("write0", "read1", "write1", "read2"):
        sample_indices = grouped_indices[group_name]
        group_samples = len(sample_indices)
        group_output = output_path.with_name(
            f"{output_path.stem}_{group_name}{output_path.suffix}"
        )
        render_plot(
            sample_indices=sample_indices,
            title=f"{block_name}: {group_name} ({group_samples} samples)",
            output_file=group_output,
            label=group_name,
        )

    # Also save an unsorted plot in original sample order (excluding sample 0).
    unsorted_output = output_path.with_name(
        f"{output_path.stem}_unsorted{output_path.suffix}"
    )
    render_plot(
        sample_indices=unsorted_indices,
        title=f"{block_name}: unsorted sample order ({len(unsorted_indices)} samples)",
        output_file=unsorted_output,
        label="unsorted",
    )

    def render_average_plot(group_name: str) -> None:
        group_indices = grouped_indices.get(group_name, [])
        if not group_indices:
            return

        _log(
            start_time,
            f"Creating averaged {group_name} waveform plot from {len(group_indices)} samples.",
        )
        avg_fig, avg_ax = plt.subplots(figsize=(12, 4))
        avg_bl_ax = avg_ax.twinx()

        for channel_name, time_vector, waveform_matrix in channel_entries:
            mean_waveform = np.mean(waveform_matrix[:, group_indices], axis=1)
            ds_time = time_vector[::effective_downsample]
            ds_mean = mean_waveform[::effective_downsample]

            if channel_name.upper() == "BL":
                avg_bl_ax.plot(
                    ds_time,
                    ds_mean,
                    label=f"BL mean ({group_name})",
                    linewidth=max(1.0, line_width),
                    color="tab:red",
                )
            else:
                avg_ax.plot(
                    ds_time,
                    ds_mean,
                    label=f"{channel_name} mean ({group_name})",
                    linewidth=max(1.0, line_width),
                )

        if show_grid:
            avg_ax.grid(True, alpha=0.25)

        avg_ax.set_xlabel("Time (s)")
        avg_ax.set_ylabel("Voltage (V)")
        avg_bl_ax.set_ylabel("BL Voltage (V)")
        avg_ax.set_xlim(0.0, READ_WINDOW_S)

        if bl_min is not None and bl_max is not None:
            if np.isclose(bl_min, bl_max):
                margin = max(abs(bl_min) * 0.05, 1e-9)
                avg_bl_ax.set_ylim(bl_min - margin, bl_max + margin)
            else:
                avg_bl_ax.set_ylim(bl_min, bl_max)

        title = f"{block_name}: {group_name} average waveform ({len(group_indices)} samples)"

        if group_name == "read1":
            read1_means_for_latency: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for channel_name, time_vector, waveform_matrix in channel_entries:
                mean_waveform = np.mean(waveform_matrix[:, group_indices], axis=1)
                read1_means_for_latency[channel_name] = (time_vector, mean_waveform)
            t_wl_half, t_bl_90, latency = _compute_latency_from_read1_means(
                read1_means_for_latency
            )
            if latency is not None:
                avg_ax.axvline(
                    t_wl_half, color="tab:green", linestyle="--", linewidth=0.9
                )
                avg_ax.axvline(
                    t_bl_90, color="tab:purple", linestyle="--", linewidth=0.9
                )
                latency_ns = latency * 1e9
                title = (
                    f"{block_name}: read1 average waveform "
                    f"({len(group_indices)} samples) | latency={latency_ns:.3f} ns"
                )
                _log(
                    start_time,
                    f"{block_name} read1 average latency={latency_ns:.3f} ns",
                )
            else:
                title = (
                    f"{block_name}: read1 average waveform "
                    f"({len(group_indices)} samples) | latency=unavailable"
                )

        avg_ax.set_title(title)
        lines_main, labels_main = avg_ax.get_legend_handles_labels()
        lines_bl, labels_bl = avg_bl_ax.get_legend_handles_labels()
        avg_ax.legend(lines_main + lines_bl, labels_main + labels_bl, loc="upper right")

        if use_tight_layout:
            avg_fig.tight_layout()
        else:
            avg_fig.subplots_adjust(left=0.08, right=0.9, top=0.9, bottom=0.14)

        avg_output = output_path.with_name(
            f"{output_path.stem}_{group_name}_average{output_path.suffix}"
        )
        _log(start_time, f"Saving {group_name} average plot to {avg_output} ...")
        avg_fig.savefig(avg_output, dpi=dpi)
        plt.close(avg_fig)
        saved_paths.append(avg_output)

    for avg_group in ("write0", "read1", "write1", "read2"):
        render_average_plot(avg_group)

    _log(start_time, f"Done. Saved {len(saved_paths)} image file(s).")
    return saved_paths


def plot_per_operation_average_grid(
    measurement_file: Path,
    output_path: Path,
    downsample: int,
    dpi: int,
) -> Path:
    """Single figure with 2x2 subplots showing the WL/BL average waveform for
    each operation (write0, read1, write1, read2) of a single dataset.
    """
    start_time = perf_counter()
    _log(
        start_time,
        f"Building per-operation average 2x2 grid plot from {measurement_file}",
    )

    block_name, channel_entries, total_samples = _extract_channel_entries_from_file(
        measurement_file
    )
    grouped_indices, _unassigned = _group_samples_by_pattern(total_samples)

    wl_entry, bl_entry = _wl_bl_from_entries(channel_entries)
    if wl_entry is None or bl_entry is None:
        raise ValueError("WL and BL channels are required for this plot.")
    wl_name, wl_time, wl_matrix = wl_entry
    bl_name, bl_time, bl_matrix = bl_entry

    effective_downsample = max(1, downsample)
    operations = ("write0", "read1", "write1", "read2")

    fig, axes_2d = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(14, 8),
        sharex=True,
        squeeze=False,
    )
    axes_flat = [axes_2d[r, c] for r in range(2) for c in range(2)]

    for ax, op_name in zip(axes_flat, operations):
        op_indices = grouped_indices.get(op_name, [])
        if not op_indices:
            ax.set_title(f"{op_name}: no samples")
            ax.set_visible(False)
            continue

        wl_mean = np.mean(wl_matrix[:, op_indices], axis=1)
        bl_mean = np.mean(bl_matrix[:, op_indices], axis=1)

        bl_ax = ax.twinx()
        wl_line, = ax.plot(
            wl_time[::effective_downsample],
            wl_mean[::effective_downsample],
            color="tab:blue",
            linewidth=1.2,
            label=f"{wl_name} mean",
        )
        bl_line, = bl_ax.plot(
            bl_time[::effective_downsample],
            bl_mean[::effective_downsample],
            color="tab:red",
            linewidth=1.2,
            label=f"{bl_name} mean",
        )

        ax.set_xlim(0.0, READ_WINDOW_S)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(f"{wl_name} (V)", color="tab:blue")
        bl_ax.set_ylabel(f"{bl_name} (V)", color="tab:red")
        ax.tick_params(axis="y", colors="tab:blue")
        bl_ax.tick_params(axis="y", colors="tab:red")
        ax.grid(True, alpha=0.25)
        ax.set_title(f"{op_name} mean ({len(op_indices)} samples)")
        ax.legend([wl_line, bl_line], [wl_line.get_label(), bl_line.get_label()],
                  loc="upper right", fontsize=8)

    folder_label = _dataset_folder_label(measurement_file)
    run_label = measurement_file.parent.name
    fig.suptitle(
        f"{folder_label} | {run_label} | {block_name} | per-operation averages",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    _log(start_time, f"Saved per-operation average grid: {output_path}")
    return output_path


def _run_folder_exports(args: argparse.Namespace) -> None:
    folder = args.combined_read1_folder
    if folder is None:
        return

    three_d_only = getattr(args, "three_d_only", False)

    if not three_d_only:
        combined_output = plot_combined_read1_averages(
            folder=folder,
            output_path=args.combined_read1_out,
            downsample=args.downsample,
            dpi=args.dpi,
            use_tight_layout=args.tight_layout,
            show_grid=args.grid,
            line_width=args.line_width,
        )
        print(f"Saved plot: {combined_output}")

    latency_3d_output = plot_latency_3d_from_folder(
        folder=folder,
        output_path=args.latency_3d_out,
        downsample=args.downsample,
        dpi=args.dpi,
        gif_output_path=args.latency_3d_gif_out,
    )
    print(f"Saved plot: {latency_3d_output}")

    write0_latency_3d_output = plot_write0_latency_3d_from_folder(
        folder=folder,
        output_path=args.write0_latency_3d_out,
        dpi=args.dpi,
        gif_output_path=args.write0_latency_3d_gif_out,
    )
    print(f"Saved plot: {write0_latency_3d_output}")

    if not three_d_only:
        individual_outputs = export_individual_read1_plots_per_dataset(
            folder=folder,
            output_folder=args.read1_individual_folder_out,
            downsample=args.downsample,
            dpi=args.dpi,
        )
        print(
            f"Saved {len(individual_outputs)} read1 individual plots in "
            f"{args.read1_individual_folder_out}"
        )

        write0_avg_outputs = export_write0_first_average_plots_per_dataset(
            folder=folder,
            output_folder=args.write0_first_average_folder_out,
            downsample=args.downsample,
            dpi=args.dpi,
        )
        print(
            f"Saved {len(write0_avg_outputs)} write0-first average plots in "
            f"{args.write0_first_average_folder_out}"
        )

        write1_avg_outputs = export_write1_first_average_plots_per_dataset(
            folder=folder,
            output_folder=args.write1_first_average_folder_out,
            downsample=args.downsample,
            dpi=args.dpi,
        )
        print(
            f"Saved {len(write1_avg_outputs)} write1-first average plots in "
            f"{args.write1_first_average_folder_out}"
        )

    write1_integral_3d_output = plot_write1_integral_3d_from_folder(
        folder=folder,
        output_path=args.write1_integral_3d_out,
        dpi=args.dpi,
        gif_output_path=args.write1_integral_3d_gif_out,
    )
    print(f"Saved plot: {write1_integral_3d_output}")

    latency_integral_3d_output = plot_latency_integral_3d_from_folder(
        folder=folder,
        output_path=args.latency_integral_3d_out,
        dpi=args.dpi,
        gif_output_path=args.latency_integral_3d_gif_out,
    )
    print(f"Saved plot: {latency_integral_3d_output}")

    first_samples_grid_output = plot_3d_first_n_samples_grid_from_folder(
        folder=folder,
        output_path=args.three_d_first_samples_out,
        dpi=args.dpi,
        n_samples=args.three_d_first_samples_count,
        downsample=args.downsample,
    )
    print(f"Saved plot: {first_samples_grid_output}")

    average_waveform_grid_output = plot_3d_average_waveform_grid_from_folder(
        folder=folder,
        output_path=args.three_d_average_waveform_out,
        dpi=args.dpi,
        downsample=args.downsample,
    )
    print(f"Saved plot: {average_waveform_grid_output}")

    write_first_samples_grid_output = plot_3d_write_first_n_samples_grid_from_folder(
        folder=folder,
        output_path=args.three_d_write_first_samples_out,
        dpi=args.dpi,
        n_samples=args.three_d_first_samples_count,
        downsample=args.downsample,
    )
    print(f"Saved plot: {write_first_samples_grid_output}")

    write_average_waveform_grid_output = plot_3d_write_average_waveform_grid_from_folder(
        folder=folder,
        output_path=args.three_d_write_average_waveform_out,
        dpi=args.dpi,
        downsample=args.downsample,
    )
    print(f"Saved plot: {write_average_waveform_grid_output}")

    latency_2d_output, integral_2d_output, write0_latency_2d_output = (
        plot_2d_slices_from_folder(
            folder=folder,
            latency_output_path=args.latency_2d_slices_out,
            integral_output_path=args.write_integral_2d_slices_out,
            dpi=args.dpi,
            fixed_wpu=args.two_d_slice_fixed_wpu,
            fixed_lacc=args.two_d_slice_fixed_lacc,
            write0_latency_output_path=args.write0_latency_2d_slices_out,
        )
    )
    print(f"Saved plot: {latency_2d_output}")
    print(f"Saved plot: {integral_2d_output}")
    if write0_latency_2d_output is not None:
        print(f"Saved plot: {write0_latency_2d_output}")

    static_power_output = plot_static_power_summary(
        folder=folder,
        output_path=args.static_power_out,
        dpi=args.dpi,
        fixed_lacc=args.two_d_slice_fixed_lacc,
        fixed_wup=args.two_d_slice_fixed_wpu,
    )
    print(f"Saved plot: {static_power_output}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Plot oscilloscope channels per sample using fast paged rendering."
        )
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=DEFAULT_FILE,
        help="Path to MeasurementData.mat",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=BASE_DIR / Path("oscilloscope_sample_plot.png"),
        help="Output image path.",
    )
    parser.add_argument(
        "--downsample",
        type=int,
        default=10,
        help="Keep every Nth point in each waveform for faster plotting.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=72,
        help="Output image DPI. Lower is faster/smaller.",
    )
    parser.add_argument(
        "--tight-layout",
        action="store_true",
        help="Use tight_layout (higher quality, slower).",
    )
    parser.add_argument(
        "--grid",
        action="store_true",
        help="Draw subplot grids (slower).",
    )
    parser.add_argument(
        "--line-width",
        type=float,
        default=0.8,
        help="Line width for plotted traces.",
    )
    parser.add_argument(
        "--combined-read1-folder",
        type=Path,
        default=None,
        help="If set, generate one combined figure with read1 averages for all MAT files under this folder.",
    )
    parser.add_argument(
        "--combined-read1-out",
        type=Path,
        default=BASE_DIR / Path("current_voltage_plot_read1_average_combined.png"),
        help="Output path for combined read1-average figure.",
    )
    parser.add_argument(
        "--combined-read1-only",
        action="store_true",
        help="Only generate the combined read1-average figure.",
    )
    parser.add_argument(
        "--three-d-only",
        action="store_true",
        help=(
            "Only generate the three 3D plots (latency, write1-integral, "
            "latency-integral); skip combined/individual/per-dataset plots."
        ),
    )
    parser.add_argument(
        "--latency-3d-out",
        type=Path,
        default=BASE_DIR / Path("read_latency_3d.png"),
        help="Output path for 3D latency plot (WPU/Lacc/latency).",
    )
    parser.add_argument(
        "--latency-3d-gif-out",
        type=Path,
        default=BASE_DIR / Path("read_latency_3d_spin.gif"),
        help="Output path for spinning 3D latency GIF.",
    )
    parser.add_argument(
        "--write0-latency-3d-out",
        type=Path,
        default=BASE_DIR / Path("write0_latency_3d.png"),
        help="Output path for 3D write0-latency plot (WPU/Lacc/write0_latency).",
    )
    parser.add_argument(
        "--write0-latency-3d-gif-out",
        type=Path,
        default=BASE_DIR / Path("write0_latency_3d_spin.gif"),
        help="Output path for spinning 3D write0-latency GIF.",
    )
    parser.add_argument(
        "--read1-individual-folder-out",
        type=Path,
        default=BASE_DIR / Path("read1_individual_per_dataset"),
        help="Output folder for per-dataset read1 individual trace plots.",
    )
    parser.add_argument(
        "--write0-first-average-folder-out",
        type=Path,
        default=BASE_DIR / Path("write0_first_average_per_dataset"),
        help="Output folder for per-dataset write0-first averaged plots.",
    )
    parser.add_argument(
        "--write1-first-average-folder-out",
        type=Path,
        default=BASE_DIR / Path("write1_first_average_per_dataset"),
        help="Output folder for per-dataset write1-first averaged plots.",
    )
    parser.add_argument(
        "--write1-integral-3d-out",
        type=Path,
        default=BASE_DIR / Path("write1_integral_3d.png"),
        help="Output path for 3D plot of write1 BL integral vs WPU/Lacc.",
    )
    parser.add_argument(
        "--write1-integral-3d-gif-out",
        type=Path,
        default=BASE_DIR / Path("write1_integral_3d_spin.gif"),
        help="Output path for spinning write1-integral 3D GIF.",
    )
    parser.add_argument(
        "--latency-integral-3d-out",
        type=Path,
        default=BASE_DIR / Path("latency_integral_3d.png"),
        help="Output path for 3D plot (y=latency, color=scaled integral).",
    )
    parser.add_argument(
        "--latency-integral-3d-gif-out",
        type=Path,
        default=BASE_DIR / Path("latency_integral_3d_spin.gif"),
        help="Output path for spinning latency-integral 3D GIF.",
    )
    parser.add_argument(
        "--three-d-first-samples-out",
        type=Path,
        default=BASE_DIR / Path("three_d_first_samples_grid.png"),
        help=(
            "Output path for the per-dataset first-N-samples grid image "
            "(one subplot per 3D-plot dataset)."
        ),
    )
    parser.add_argument(
        "--three-d-first-samples-count",
        type=int,
        default=100,
        help="Number of first sweeps to plot per dataset in the first-samples grid.",
    )
    parser.add_argument(
        "--three-d-average-waveform-out",
        type=Path,
        default=BASE_DIR / Path("three_d_average_waveform_grid.png"),
        help=(
            "Output path for the per-dataset average-waveform grid image "
            "(one subplot per 3D-plot dataset, mean across all sweeps)."
        ),
    )
    parser.add_argument(
        "--three-d-write-first-samples-out",
        type=Path,
        default=BASE_DIR / Path("three_d_write_first_samples_grid.png"),
        help=(
            "Output path for the per-dataset first-N-samples grid image, "
            "restricted to the write0-first sample subset that feeds the "
            "write-integral 3D plot."
        ),
    )
    parser.add_argument(
        "--three-d-write-average-waveform-out",
        type=Path,
        default=BASE_DIR / Path("three_d_write_average_waveform_grid.png"),
        help=(
            "Output path for the per-dataset average-waveform grid image "
            "computed over the write0-first sample subset (matches the "
            "write-integral 3D plot)."
        ),
    )
    parser.add_argument(
        "--latency-2d-slices-out",
        type=Path,
        default=BASE_DIR / Path("latency_2d_slices.png"),
        help=(
            "Output path for 2D slices of the latency 3D plot "
            "(Lacc sweep at fixed WPU + WPU sweep at fixed Lacc)."
        ),
    )
    parser.add_argument(
        "--write-integral-2d-slices-out",
        type=Path,
        default=BASE_DIR / Path("write_integral_2d_slices.png"),
        help=(
            "Output path for 2D slices of the write-integral 3D plot "
            "(Lacc sweep at fixed WPU + WPU sweep at fixed Lacc)."
        ),
    )
    parser.add_argument(
        "--write0-latency-2d-slices-out",
        type=Path,
        default=BASE_DIR / Path("write0_latency_2d_slices.png"),
        help=(
            "Output path for 2D slices of the write0-latency 3D plot "
            "(Lacc sweep at fixed WPU + WPU sweep at fixed Lacc)."
        ),
    )
    parser.add_argument(
        "--two-d-slice-fixed-wpu",
        type=float,
        default=130.0,
        help="WPU value used for the Lacc-sweep slice panel.",
    )
    parser.add_argument(
        "--two-d-slice-fixed-lacc",
        type=float,
        default=50.0,
        help="Lacc value used for the WPU-sweep slice panel.",
    )
    parser.add_argument(
        "--per-op-average-out",
        type=Path,
        default=BASE_DIR / Path("per_operation_average_grid.png"),
        help=(
            "Output path for the 2x2 per-operation average grid (write0, "
            "read1, write1, read2) computed from --file."
        ),
    )
    parser.add_argument(
        "--static-power-out",
        type=Path,
        default=BASE_DIR / Path("static_power_summary.png"),
        help=(
            "Output path for the 2-panel static-power summary plot "
            "(WPU and Lacc slices) using the same datasets as the 3D plots."
        ),
    )
    parser.add_argument(
        "--vdd-compare-folder",
        type=Path,
        default=None,
        help="If set, generate VDD-vs-latency and VDD-vs-integral comparison plots for datasets under this folder.",
    )
    parser.add_argument(
        "--vdd-latency-out",
        type=Path,
        default=BASE_DIR / Path("vdd_vs_latency.png"),
        help="Output path for VDD vs read latency plot.",
    )
    parser.add_argument(
        "--vdd-integral-out",
        type=Path,
        default=BASE_DIR / Path("vdd_vs_integral.png"),
        help="Output path for VDD vs write0 integral plot.",
    )
    parser.add_argument(
        "--vdd-write0-latency-out",
        type=Path,
        default=BASE_DIR / Path("vdd_vs_write0_latency.png"),
        help="Output path for VDD vs write0 latency plot.",
    )
    args = parser.parse_args()

    if not args.combined_read1_only and not args.three_d_only:
        outputs = plot_oscilloscope_channels(
            measurement_file=args.file,
            output_path=args.out,
            downsample=args.downsample,
            dpi=args.dpi,
            use_tight_layout=args.tight_layout,
            show_grid=args.grid,
            line_width=args.line_width,
        )
        for saved in outputs:
            print(f"Saved plot: {saved}")

        per_op_grid = plot_per_operation_average_grid(
            measurement_file=args.file,
            output_path=args.per_op_average_out,
            downsample=args.downsample,
            dpi=args.dpi,
        )
        print(f"Saved plot: {per_op_grid}")

    _run_folder_exports(args)

    if args.vdd_compare_folder is not None:
        latency_plot, integral_plot, write0_latency_plot = (
            plot_vdd_vs_latency_and_integral(
                folder=args.vdd_compare_folder,
                latency_output_path=args.vdd_latency_out,
                integral_output_path=args.vdd_integral_out,
                dpi=args.dpi,
                write0_latency_output_path=args.vdd_write0_latency_out,
            )
        )
        print(f"Saved plot: {latency_plot}")
        print(f"Saved plot: {integral_plot}")
        if write0_latency_plot is not None:
            print(f"Saved plot: {write0_latency_plot}")


if __name__ == "__main__":
    main()