from typing import Any, Dict, List, Optional

import phidl.geometry as pg
from phidl import Device, LayerSet

from transistor import TransistorConfig, default_layers, transistor


def _linspace(start: float, stop: float, count: int) -> List[float]:
    if count <= 1:
        return [start]
    step = (stop - start) / (count - 1)
    return [start + idx * step for idx in range(count)]


def _build_single_transistor_sweep(
    layer_set: LayerSet,
    *,
    length_start: float,
    length_stop: float,
    width_start: float,
    width_stop: float,
    length_increments: int,
    width_increments: int,
    l_overlap: float,
    grid_aspect_ratio: float,
    title: Optional[str] = None,
    show_title: bool = True,
) -> Device:
    block = Device("TRANSISTOR_SWEEP_BLOCK")
    gate_layer = layer_set["gate"].gds_layer

    if grid_aspect_ratio <= 0:
        raise ValueError("grid_aspect_ratio must be > 0.")

    length_values = _linspace(length_start, length_stop, length_increments)
    width_values = _linspace(width_start, width_stop, width_increments)

    # transistor() uses W_mesa - 6 for source/drain width, so keep width positive.
    min_valid_w_mesa = 6.1

    placed_refs = []
    max_cell_width = 0.0
    max_cell_height = 0.0

    for length in length_values:
        for width_requested in width_values:
            width_effective = max(width_requested, min_valid_w_mesa)
            # Keep source/drain geometry valid as L_gate scales.
            l_mesa = length + 2 * l_overlap + 6

            cell = Device(
                f"T_LG_{length:.2f}_W_REQ_{width_requested:.2f}_W_{width_effective:.2f}"
            )
            t_ref = cell << transistor(
                config=TransistorConfig(
                    L_gate=length,
                    L_overlap=l_overlap,
                    L_mesa=l_mesa,
                    W_mesa=width_effective,
                    add_pads=True,
                    show_text=False,
                ),
                layer_set=layer_set,
            )

            label = cell << pg.text(
                f"L={length:.1f}  W={width_requested:.1f}",
                size=8,
                layer=gate_layer,
            )
            label.center = (t_ref.x, t_ref.ymin - 16)

            cell.move(-cell.center)
            ref = block << cell
            placed_refs.append(ref)
            max_cell_width = max(max_cell_width, ref.xsize)
            max_cell_height = max(max_cell_height, ref.ysize)

    pitch_x = max_cell_width + 40.0
    pitch_y = max_cell_height + 30.0
    total_cells = len(placed_refs)
    if total_cells:
        target_cols = int((total_cells * grid_aspect_ratio) ** 0.5)
        cols = max(1, target_cols)
        while cols * ((total_cells + cols - 1) // cols) < total_cells:
            cols += 1

        for idx, ref in enumerate(placed_refs):
            row_idx = idx // cols
            col_idx = idx % cols
            ref.center = (col_idx * pitch_x, -row_idx * pitch_y)

    if show_title:
        block_title = title or (
            f"L={length_start:g}..{length_stop:g} ({length_increments}), "
            f"W={width_start:g}..{width_stop:g} ({width_increments})"
        )
        title_ref = block << pg.text(
            block_title,
            size=16,
            layer=gate_layer,
        )
        if placed_refs:
            x_min = min(r.xmin for r in placed_refs)
            x_max = max(r.xmax for r in placed_refs)
            y_max = max(r.ymax for r in placed_refs)
            title_ref.center = ((x_min + x_max) / 2, y_max + 28)

    block.move(-block.center)
    return block


def build_transistor_sweep(
    layer_set: LayerSet,
    length_start: float = 1,
    length_stop: float = 10,
    width_start: float = 100.0,
    width_stop: float = 200.0,
    length_increments: int = 10,
    width_increments: int = 11,
    l_overlap: float = 2.0,
    grid_aspect_ratio: float = .72,
    sweep_ranges: Optional[List[Dict[str, Any]]] = None,
    range_gap: float = 120.0,
    show_title: bool = True,
) -> Device:
    """
    Build a transistor matrix sweep:
    - L_gate swept from length_start..length_stop
    - W_mesa swept from width_start..width_stop
    - length_increments points on the length axis
    - width_increments points on the width axis

    Optional:
    - sweep_ranges: list of dictionaries to sweep multiple ranges within one
      unified grid. Each range may override:
      length_start, length_stop, width_start, width_stop, length_increments,
      width_increments, l_overlap, title
    - grid_aspect_ratio controls the placement of the unified grid when
      sweep_ranges is provided.
    - range_gap is kept for API compatibility and is ignored in unified-grid mode.
    """
    top = Device("TRANSISTOR_LENGTH_WIDTH_SWEEP")
    gate_layer = layer_set["gate"].gds_layer

    if not sweep_ranges:
        block = _build_single_transistor_sweep(
            layer_set=layer_set,
            length_start=length_start,
            length_stop=length_stop,
            width_start=width_start,
            width_stop=width_stop,
            length_increments=length_increments,
            width_increments=width_increments,
            l_overlap=l_overlap,
            grid_aspect_ratio=grid_aspect_ratio,
            title=(
                f"Transistor sweep: L={length_start:g}..{length_stop:g} "
                f"({length_increments}), W={width_start:g}..{width_stop:g} "
                f"({width_increments})"
            ),
            show_title=show_title,
        )
        _ = top << block
    else:
        if grid_aspect_ratio <= 0:
            raise ValueError("grid_aspect_ratio must be > 0.")

        # transistor() uses W_mesa - 6 for source/drain width, so keep width positive.
        min_valid_w_mesa = 6.1
        placed_refs = []
        max_cell_width = 0.0
        max_cell_height = 0.0

        for sweep_range in sweep_ranges:
            range_title = sweep_range.get("title")
            range_length_start = float(sweep_range.get("length_start", length_start))
            range_length_stop = float(sweep_range.get("length_stop", length_stop))
            range_width_start = float(sweep_range.get("width_start", width_start))
            range_width_stop = float(sweep_range.get("width_stop", width_stop))
            range_length_increments = int(
                sweep_range.get("length_increments", length_increments)
            )
            range_width_increments = int(
                sweep_range.get("width_increments", width_increments)
            )
            range_l_overlap = float(sweep_range.get("l_overlap", l_overlap))

            length_values = _linspace(
                range_length_start, range_length_stop, range_length_increments
            )
            width_values = _linspace(range_width_start, range_width_stop, range_width_increments)

            for length in length_values:
                for width_requested in width_values:
                    width_effective = max(width_requested, min_valid_w_mesa)
                    l_mesa = length + 2 * range_l_overlap + 6

                    cell = Device(
                        f"T_LG_{length:.2f}_W_REQ_{width_requested:.2f}_W_{width_effective:.2f}"
                    )
                    t_ref = cell << transistor(
                        config=TransistorConfig(
                            L_gate=length,
                            L_overlap=range_l_overlap,
                            L_mesa=l_mesa,
                            W_mesa=width_effective,
                            add_pads=True,
                            show_text=False,
                        ),
                        layer_set=layer_set,
                    )

                    label_text = f"L={length:.1f}  W={width_requested:.1f}"
                    if range_title:
                        label_text = f"{range_title} | {label_text}"
                    label = cell << pg.text(
                        label_text,
                        size=8,
                        layer=gate_layer,
                    )
                    label.center = (t_ref.x, t_ref.ymin - 16)

                    cell.move(-cell.center)
                    ref = top << cell
                    placed_refs.append(ref)
                    max_cell_width = max(max_cell_width, ref.xsize)
                    max_cell_height = max(max_cell_height, ref.ysize)

        pitch_x = max_cell_width + 40.0
        pitch_y = max_cell_height + 30.0
        total_cells = len(placed_refs)
        if total_cells:
            target_cols = int((total_cells * grid_aspect_ratio) ** 0.5)
            cols = max(1, target_cols)
            while cols * ((total_cells + cols - 1) // cols) < total_cells:
                cols += 1

            for idx, ref in enumerate(placed_refs):
                row_idx = idx // cols
                col_idx = idx % cols
                ref.center = (col_idx * pitch_x, -row_idx * pitch_y)

        if show_title:
            title = top << pg.text(
                f"Transistor sweep ranges ({len(sweep_ranges)})",
                size=24,
                layer=gate_layer,
            )
            if placed_refs:
                all_x_min = min(r.xmin for r in placed_refs)
                all_x_max = max(r.xmax for r in placed_refs)
                all_y_max = max(r.ymax for r in placed_refs)
                title.center = ((all_x_min + all_x_max) / 2, all_y_max + 42)

    top.move(-top.center)
    return top


if __name__ == "__main__":
    ls = default_layers()
    D = build_transistor_sweep(layer_set=ls)
    D.write_gds(
        "ITO-TFT-Transistor-LW-Sweep.gds",
        unit=1e-6,
        precision=1e-9,
        auto_rename=True,
        max_cellname_length=28,
        cellname="top",
    )
