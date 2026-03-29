import phidl.geometry as pg
from phidl import Device, LayerSet

from transistor import default_layers
from transistor_sweep_layout import build_transistor_sweep
from inverter_sweep_layout import build_inverter_sweep
from double_inverter_sweep_layout import build_double_inverter_sweep
from sram_sweep_layout import build_sram_sweep


def build_combined_sweep_die(
    layer_set: LayerSet,
    block_gap_x: float = 300.0,
    block_gap_y: float = 300.0,
    show_sweep_titles: bool = False,
) -> Device:
    top = Device("COMBINED_SWEEP_DIE")
    gate_layer = layer_set["gate"].gds_layer

    # Build all transistor sweep variants in one call.
    transistor_sweep = build_transistor_sweep(
        layer_set=layer_set,
        sweep_ranges=[
            {
                # W_PU sweep: 20..150 with constant L_PU=2
                "length_start": 2.0,
                "length_stop": 2.0,
                "width_start": 20.0,
                "width_stop": 150.0,
                "length_increments": 1,
                "width_increments": 11,
                "grid_aspect_ratio": 1,
                "title": "PU width sweep",
            },
            {
                # L_access sweep: 20..50 step 5 with constant W_access=10
                "length_start": 20.0,
                "length_stop": 50.0,
                "width_start": 10.0,
                "width_stop": 10.0,
                "length_increments": 7,
                "width_increments": 1,
                "grid_aspect_ratio": 1,
                "title": "Access length sweep",
            },
            {
                # Single reference transistor: W=10, L=10
                "length_start": 10.0,
                "length_stop": 10.0,
                "width_start": 10.0,
                "width_stop": 10.0,
                "length_increments": 1,
                "width_increments": 1,
                "title": "Single reference transistor",
            },
        ],
        range_gap=120.0,
        grid_aspect_ratio=3,
        show_title=show_sweep_titles,
    )
    inverter_sweep = build_inverter_sweep(
        layer_set=layer_set,
        pullup_l=2.0,
        pulldown_l=10.0,
        pullup_w_start=20.0,
        pullup_w_stop=150.0,
        pullup_w_step=10.0,
        pulldown_w_start=10.0,
        pulldown_w_stop=10.0,
        pulldown_w_step=10.0,
        grid_aspect_ratio=5,
        show_title=show_sweep_titles,
    )
    double_inverter_sweep = build_double_inverter_sweep(
        layer_set=layer_set,
        pullup_l=2.0,
        pulldown_l=10.0,
        pullup_w_start=20.0,
        pullup_w_stop=150.0,
        pullup_w_step=10.0,
        pulldown_w_start=10.0,
        pulldown_w_stop=10.0,
        pulldown_w_step=10.0,
        io_pad_gap=60.0,
        wraparound_drop_ratio_to_spacing=1.5,
        grid_aspect_ratio=5,
        show_title=show_sweep_titles,
    )
    sram_sweep = build_sram_sweep(
        layer_set=layer_set,
        access_w= 10.0,
        access_l_start=20.0,
        access_l_stop=50.0,
        access_l_step=5.0,
        pullup_l=10.0,
        pulldown_w=10.0,
        pulldown_l=10.0,
        pullup_w_start=20.0,
        pullup_w_stop=150.0,
        pullup_w_step=10.0,
        wraparound_drop_ratio_to_spacing=1.5,
        grid_aspect_ratio=0.55,
        show_title=show_sweep_titles,
    )

    t_ref = top << transistor_sweep
    i_ref = top << inverter_sweep
    d_ref = top << double_inverter_sweep
    s_ref = top << sram_sweep
    s2_ref = top << sram_sweep

    # Place transistor, inverter, and double inverter side-by-side on top row.
    top_row_total_w = t_ref.xsize + i_ref.xsize + d_ref.xsize + 2 * block_gap_x
    top_row_left_edge = -top_row_total_w / 2
    sram_row_total_w = s_ref.xsize + s2_ref.xsize + block_gap_x
    sram_row_left_edge = -sram_row_total_w / 2

    # Keep top sweeps essentially touching the SRAM top edge.
    top_to_sram_gap = 40.0
    s_ref.center = (sram_row_left_edge + s_ref.xsize / 2, 0)
    s2_ref.center = (s_ref.xmax + block_gap_x - 250 + s2_ref.xsize / 2, 0)
    sram_top = max(s_ref.ymax, s2_ref.ymax)
    target_top_row_ymin = sram_top + top_to_sram_gap

    t_ref.center = (top_row_left_edge + t_ref.xsize / 2, 0)
    i_ref.center = (t_ref.xmax + block_gap_x + i_ref.xsize / 2, 0)
    d_ref.center = (i_ref.xmax + block_gap_x + d_ref.xsize / 2, 0)
    t_ref.movey(target_top_row_ymin - t_ref.ymin)
    i_ref.movey(target_top_row_ymin - i_ref.ymin)
    d_ref.movey(target_top_row_ymin - d_ref.ymin)

    top_text_ymax = max(t_ref.ymax, i_ref.ymax, d_ref.ymax)
    if show_sweep_titles:
        label_size = 45
        t_label = top << pg.text("Transistor Sweep", size=label_size, layer=gate_layer)
        i_label = top << pg.text("Inverter Sweep", size=label_size, layer=gate_layer)
        d_label = top << pg.text("Double Inverter Sweep", size=label_size, layer=gate_layer)
        s_label = top << pg.text("SRAM Sweep", size=label_size, layer=gate_layer)
        s2_label = top << pg.text("SRAM Sweep 2", size=label_size, layer=gate_layer)
        t_label.center = (t_ref.x, t_ref.ymax + 100)
        i_label.center = (i_ref.x, i_ref.ymax + 100)
        d_label.center = (d_ref.x, d_ref.ymax + 100)
        s_label.center = (s_ref.x, s_ref.ymax + 100)
        s2_label.center = (s2_ref.x, s2_ref.ymax + 100)
        top_text_ymax = max(t_label.ymax, i_label.ymax, d_label.ymax)


    top.move(-top.center)
    return top


if __name__ == "__main__":
    ls = default_layers()
    D = build_combined_sweep_die(layer_set=ls)
    D.write_gds(
        "ITO-TFT-Combined-Sweep-Die.gds",
        unit=1e-6,
        precision=1e-9,
        auto_rename=True,
        max_cellname_length=28,
        cellname="top",
    )
