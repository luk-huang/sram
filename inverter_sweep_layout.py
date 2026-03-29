from dataclasses import replace
from typing import List

import phidl.geometry as pg
from phidl import Device, LayerSet

from inverter import InverterConfig, InverterTransistorConfig, inverter
from transistor import TransistorConfig, default_layers


def _arange_inclusive(start: float, stop: float, step: float) -> List[float]:
    if step <= 0:
        raise ValueError("step must be positive")
    values = []
    current = start
    while current <= stop + 1e-9:
        values.append(round(current, 6))
        current += step
    return values


def build_inverter_sweep(
    layer_set: LayerSet,
    pullup_l: float = 1.0,
    pulldown_l: float = 1.5,
    pullup_w_start: float = 100.0,
    pullup_w_stop: float = 200.0,
    pullup_w_step: float = 10.0,
    pulldown_w_start: float = 10.0,
    pulldown_w_stop: float = 50.0,
    pulldown_w_step: float = 10.0,
    l_overlap: float = 2.0,
    add_pads: bool = True,
    grid_aspect_ratio: float = .72,
    show_title: bool = True,
) -> Device:
    """
    Build inverter sweep matrix with:
    - fixed pull-up L_gate and pull-down L_gate
    - pull-up W_mesa sweep over [pullup_w_start, pullup_w_stop] in pullup_w_step
    - pull-down W_mesa sweep over [pulldown_w_start, pulldown_w_stop] in pulldown_w_step
    """
    top = Device("INVERTER_SWEEP")
    gate_layer = layer_set["gate"].gds_layer

    if grid_aspect_ratio <= 0:
        raise ValueError("grid_aspect_ratio must be > 0.")

    pullup_w_values = _arange_inclusive(pullup_w_start, pullup_w_stop, pullup_w_step)
    pulldown_w_values = _arange_inclusive(
        pulldown_w_start, pulldown_w_stop, pulldown_w_step
    )

    placed_refs = []
    max_cell_width = 0.0
    max_cell_height = 0.0

    for pullup_w in pullup_w_values:
        for pulldown_w in pulldown_w_values:
            pullup_l_mesa = pullup_l + 2 * l_overlap + 6
            pulldown_l_mesa = pulldown_l + 2 * l_overlap + 6

            inv_cfg = InverterConfig(
                transistor=InverterTransistorConfig(
                    shared=TransistorConfig(
                        L_overlap=l_overlap,
                        add_pads=False,
                        show_text=False,
                    ),
                    pull_up=TransistorConfig(
                        W_mesa=pullup_w,
                        L_gate=pullup_l,
                        L_mesa=pullup_l_mesa,
                        add_pads=False,
                        show_text=False,
                    ),
                    pull_down=TransistorConfig(
                        W_mesa=pulldown_w,
                        L_gate=pulldown_l,
                        L_mesa=pulldown_l_mesa,
                        add_pads=False,
                        show_text=False,
                    ),
                ),
                add_pads=add_pads,
                show_labels=False,
            )

            cell = Device(f"INV_WPU_{pullup_w:.1f}_WPD_{pulldown_w:.1f}")
            inv_ref = cell << inverter(inverter_config=inv_cfg, layer_set=layer_set)
            label = cell << pg.text(
                f"Wpu={pullup_w:.0f}  Wpd={pulldown_w:.0f}",
                size=10,
                layer=gate_layer,
            )
            label.center = (inv_ref.x, inv_ref.ymin - 18)

            cell.move(-cell.center)
            ref = top << cell
            placed_refs.append(ref)
            max_cell_width = max(max_cell_width, ref.xsize)
            max_cell_height = max(max_cell_height, ref.ysize)

    pitch_x = max_cell_width + 60.0
    pitch_y = max_cell_height + 60.0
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
            (
                f"Inverter sweep: Lpu={pullup_l:g}, Lpd={pulldown_l:g}, "
                f"Wpu={pullup_w_start:g}..{pullup_w_stop:g} step {pullup_w_step:g}, "
                f"Wpd={pulldown_w_start:g}..{pulldown_w_stop:g} step {pulldown_w_step:g}"
            ),
            size=18,
            layer=gate_layer,
        )
        if placed_refs:
            x_min = min(r.xmin for r in placed_refs)
            x_max = max(r.xmax for r in placed_refs)
            y_max = max(r.ymax for r in placed_refs)
            title.center = ((x_min + x_max) / 2, y_max + 35)

    top.move(-top.center)
    return top


if __name__ == "__main__":
    ls = default_layers()
    D = build_inverter_sweep(layer_set=ls)
    D.write_gds(
        "ITO-TFT-Inverter-Sweep.gds",
        unit=1e-6,
        precision=1e-9,
        auto_rename=True,
        max_cellname_length=28,
        cellname="top",
    )
