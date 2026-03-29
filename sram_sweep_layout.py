from dataclasses import replace
from typing import List

import phidl.geometry as pg
from phidl import Device, LayerSet

from transistor import TransistorConfig, default_layers
from inverter import InverterTransistorConfig
from double_inverter import DoubleInverterConfig
from sram import SRAMConfig, sram


def _linspace(start: float, stop: float, count: int) -> List[float]:
    if count <= 1:
        return [start]
    step = (stop - start) / (count - 1)
    return [start + idx * step for idx in range(count)]


def _inclusive_range(start: float, stop: float, step: float) -> List[float]:
    if step <= 0:
        raise ValueError("step must be > 0.")
    values: List[float] = []
    current = start
    # Small epsilon avoids dropping the final value due to float roundoff.
    while current <= stop + 1e-9:
        values.append(current)
        current += step
    return values


def build_sram_sweep(
    layer_set: LayerSet,
    access_w: float = 10.0,
    access_l_start: float = 10.0,
    access_l_stop: float = 30.0,
    access_l_step: float = 5.0,
    pullup_l: float = 2.0,
    pulldown_w: float = 10.0,
    pulldown_l: float = 10.0,
    pullup_w_start: float = 50.0,
    pullup_w_stop: float = 150.0,
    pullup_w_step: float = 10.0,
    wraparound_drop_ratio_to_spacing: float = 3.0,
    grid_aspect_ratio: float = .72,
    show_title: bool = True,
) -> Device:
    """
    Build a matrix of SRAM cells:
    - Access transistor: W=50, Lg=3 (defaults)
    - Pull-up: Lg=1, W swept from 100..200
    - Pull-down: Lg=1.5, W swept from 1..10
    - Cell placement grid shape controlled by cols/rows ratio.
    """
    top = Device("SRAM_SWEEP")
    gate_layer = layer_set["gate"].gds_layer

    if grid_aspect_ratio <= 0:
        raise ValueError("grid_aspect_ratio must be > 0.")

    pullup_w_values = _inclusive_range(pullup_w_start, pullup_w_stop, pullup_w_step)
    access_l_values = _inclusive_range(access_l_start, access_l_stop, access_l_step)

    # transistor() uses W_mesa - 6 for source/drain geometry; keep this positive.
    min_valid_w_mesa = 6.1

    shared_cfg = TransistorConfig(add_pads=False, show_text=False)
    access_cfg_base = TransistorConfig(add_pads=False, show_text=False)

    placed_refs = []
    max_cell_width = 0.0
    max_cell_height = 0.0

    # Build all sweep cells first; placement is handled afterward.
    for pullup_w in pullup_w_values:
        for access_l in access_l_values:
            # pulldown_w_effective = max(pulldown_w, min_valid_w_mesa)
            pulldown_w_effective = pulldown_w
            pullup_l_mesa = pullup_l + 2 * shared_cfg.L_overlap + 6
            pulldown_l_mesa = pulldown_l + 2 * shared_cfg.L_overlap + 6

            left_cfg = InverterTransistorConfig(
                shared=replace(shared_cfg),
                pull_up=TransistorConfig(
                    W_mesa=pullup_w,
                    L_gate=pullup_l,
                    L_mesa=pullup_l_mesa,
                    add_pads=False,
                    show_text=False,
                ),
                pull_down=TransistorConfig(
                    W_mesa=pulldown_w_effective,
                    L_gate=pulldown_l,
                    L_mesa=pulldown_l_mesa,
                    add_pads=False,
                    show_text=False,
                ),
            )
            right_cfg = replace(left_cfg)

            sram_cfg = SRAMConfig(
                double_inverter=DoubleInverterConfig(
                    left=left_cfg,
                    right=right_cfg,
                    wraparound_drop_ratio_to_spacing=wraparound_drop_ratio_to_spacing,
                    add_io_pads=False,
                    add_supply_pads=True,
                    add_text=False,
                ),
                access_transistor=replace(
                    access_cfg_base,
                    W_mesa=access_w,
                    L_gate=access_l,
                    L_mesa=access_l + 2 * access_cfg_base.L_overlap + 6,
                    show_text=False,
                ),
                add_text=False,
            )

            cell = Device(
                f"Wpu={pullup_w:.1f}  Lacc={access_l:.1f}",
            )
            sram_ref = cell << sram(config=sram_cfg, layer_set=layer_set)

            label = cell << pg.text(
                f"Wpu={pullup_w:.1f}  Lacc={access_l:.1f}",
                size=18,
                layer=gate_layer,
            )
            label.center = (sram_ref.x, sram_ref.ymin - 28)

            cell.move(-cell.center)
            ref = top << cell
            placed_refs.append(ref)
            max_cell_width = max(max_cell_width, ref.xsize)
            max_cell_height = max(max_cell_height, ref.ysize)

    # Use a global pitch so all cells have consistent spacing in both axes.
    pitch_x = max_cell_width + 20.0
    pitch_y = max_cell_height + 120.0
    total_cells = len(placed_refs)
    if total_cells:
        # Target cols/rows ~= grid_aspect_ratio with enough slots for all cells.
        target_cols = int((total_cells * grid_aspect_ratio) ** 0.5)
        cols = max(1, target_cols)
        while cols * ((total_cells + cols - 1) // cols) < total_cells:
            cols += 1

        for idx, ref in enumerate(placed_refs):
            row_idx = idx // cols
            col_idx = idx % cols
            ref.center = (col_idx * pitch_x, -row_idx * pitch_y)

    if show_title:
        # Axis labels for sweep readability.
        title = top << pg.text(
            (
                f"SRAM sweep: Wpu={pullup_w_start:g}..{pullup_w_stop:g}(step {pullup_w_step:g}), "
                f"Lacc={access_l_start:g}..{access_l_stop:g}(step {access_l_step:g}), "
                f"Lpu={pullup_l:g}, Wpd={pulldown_w:g}, Lpd={pulldown_l:g}, Wacc={access_w:g}"
            ),
            size=28,
            layer=gate_layer,
        )
        if placed_refs:
            x_min = min(r.xmin for r in placed_refs)
            x_max = max(r.xmax for r in placed_refs)
            y_max = max(r.ymax for r in placed_refs)
            title.center = ((x_min + x_max) / 2, y_max + 75)

    top.move(-top.center)
    return top


def build_single_sram(
    layer_set: LayerSet,
    access_w: float = 50.0,
    access_l: float = 3.0,
    pullup_w: float = 150.0,
    pullup_l: float = 1.0,
    pulldown_w: float = 6.1,
    pulldown_l: float = 1.5,
) -> Device:
    top = Device("SRAM_SINGLE")
    gate_layer = layer_set["gate"].gds_layer

    shared_cfg = TransistorConfig(add_pads=False, show_text=False)
    pulldown_w_effective = max(pulldown_w, 6.1)
    pullup_l_mesa = pullup_l + 2 * shared_cfg.L_overlap + 6
    pulldown_l_mesa = pulldown_l + 2 * shared_cfg.L_overlap + 6

    left_cfg = InverterTransistorConfig(
        shared=replace(shared_cfg),
        pull_up=TransistorConfig(
            W_mesa=pullup_w,
            L_gate=pullup_l,
            L_mesa=pullup_l_mesa,
            add_pads=False,
            show_text=False,
        ),
        pull_down=TransistorConfig(
            W_mesa=pulldown_w_effective,
            L_gate=pulldown_l,
            L_mesa=pulldown_l_mesa,
            add_pads=False,
            show_text=False,
        ),
    )
    right_cfg = replace(left_cfg)

    sram_cfg = SRAMConfig(
        double_inverter=DoubleInverterConfig(
            left=left_cfg,
            right=right_cfg,
            add_io_pads=False,
            add_supply_pads=True,
            add_text=False,
        ),
        access_transistor=TransistorConfig(
            W_mesa=access_w,
            L_gate=access_l,
            L_mesa=access_l + 2 * shared_cfg.L_overlap + 6,
            add_pads=False,
            show_text=False,
        ),
        add_text=True,
    )

    sram_ref = top << sram(config=sram_cfg, layer_set=layer_set)
    # Rotate debug view to make high-W / low-L geometry easier to inspect.
    sram_ref.rotate(90)
    label = top << pg.text(
        f"Single SRAM: Wpu={pullup_w:.1f}, Wpd_req={pulldown_w:.1f}, Wpd={pulldown_w_effective:.1f}",
        size=20,
        layer=gate_layer,
    )
    label.center = (sram_ref.x, sram_ref.ymin - 40)

    top.move(-top.center)
    return top


if __name__ == "__main__":
    ls = default_layers()
    D = build_sram_sweep(layer_set=ls)
    D.write_gds(
        "ITO-TFT-SRAM-Sweep.gds",
        unit=1e-6,
        precision=1e-9,
        auto_rename=True,
        max_cellname_length=28,
        cellname="top",
    )
