import math
import phidl.geometry as pg
from phidl import Device, LayerSet
from phidl import set_quickplot_options
from dataclasses import dataclass, field, replace

from typing import Any, Optional, Tuple, cast, Literal
from transistor import TransistorConfig, transistor
from inverter import (
    InverterAnchors,
    InverterTransistorConfig,
    add_horizontal_trace,
    add_vertical_trace,
    default_layers,
    merge_transistor_config,
    rotated_transistor_anchors,
)




set_quickplot_options(blocking=True)


@dataclass
class DoubleInverterConfig:
    left: InverterTransistorConfig = field(
        default_factory=InverterTransistorConfig
    )
    right: InverterTransistorConfig = field(
        default_factory=InverterTransistorConfig
    )
    wire_width: float = 5
    rail_width: float = 15
    device_spacing_factor: float = 5
    inverter_gap_factor: float = .25
    supply_rail_margin_factor: float = 3
    wraparound_drop_ratio_to_spacing: float = 3.0
    wraparound_left_ratio_to_gap: float = 0.75
    wraparound_right_ratio_to_gap: float = 0.75
    wraparound_pad_clearance: float = 10
    add_io_pads: bool = True
    io_pad_size: Tuple[float, float] = (100, 100)
    io_pad_gap: float = 10
    add_supply_pads: bool = True
    supply_pad_size: Tuple[float, float] = (100, 100)
    add_text: bool = True


def add_segment_trace(
    device: Device,
    start: Tuple[float, float],
    end: Tuple[float, float],
    width: float,
    layer: int,
    overlap_extension: Optional[float] = None,
) -> Any:
    extension = width / 2 if overlap_extension is None else overlap_extension
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = math.hypot(dx, dy) + 2 * extension

    trace = cast(Any, device << pg.rectangle((length, width), layer=layer))
    angle = math.degrees(math.atan2(dy, dx))
    trace.rotate(angle)
    trace.center = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
    return trace


def add_labels(
    device: Device,
    layer: int,
    left_top: InverterAnchors,
    left_bottom: InverterAnchors,
    right_top: InverterAnchors,
    right_bottom: InverterAnchors,
    vdd_y: float,
    gnd_y: float,
    left_output_x: float,
    right_output_branch: Tuple[float, float],
    vdd_pad: Optional[Any] = None,
    gnd_pad: Optional[Any] = None,
) -> None:
    vdd_label = cast(Any, device << pg.text("V_DD", size=12, layer=layer))
    gnd_label = cast(Any, device << pg.text("V_ground", size=8, layer=layer))

    if vdd_pad is not None:
        vdd_label.center = (vdd_pad.x, vdd_pad.ymax + vdd_label.ysize / 2 + 8)
    else:
        vdd_label.center = (0, vdd_y + 22)

    if gnd_pad is not None:
        gnd_label.center = (gnd_pad.x, gnd_pad.ymin - gnd_label.ysize / 2 - 20)
    else:
        gnd_label.center = (0, gnd_y - 45)


def double_inverter(
    config: DoubleInverterConfig = DoubleInverterConfig(),
    layer_set: Optional[LayerSet] = None,
) -> Device:
    if layer_set is None:
        layer_set = default_layers()

    wire_width = config.wire_width
    rail_width = config.rail_width
    gate_layer = layer_set["gate"].gds_layer
    metal_layer = layer_set["sourcedrain"].gds_layer

    left_pull_up_config = replace(
        merge_transistor_config(config.left.shared, config.left.pull_up, layer_set=layer_set),
        add_pads=False,
        show_text=False,
    )
    left_pull_down_config = replace(
        merge_transistor_config(config.left.shared, config.left.pull_down, layer_set=layer_set),
        add_pads=False,
        show_text=False,
    )
    right_pull_up_config = replace(
        merge_transistor_config(config.right.shared, config.right.pull_up, layer_set=layer_set),
        add_pads=False,
        show_text=False,
    )
    right_pull_down_config = replace(
        merge_transistor_config(config.right.shared, config.right.pull_down, layer_set=layer_set),
        add_pads=False,
        show_text=False,
    )

    vertical_spacing = config.device_spacing_factor * max(
        left_pull_up_config.L_mesa,
        left_pull_down_config.L_mesa,
        right_pull_up_config.L_mesa,
        right_pull_down_config.L_mesa,
    )

    D = Device("DOUBLE_INVERTER")

    left_top = cast(Any, D << transistor(left_pull_up_config, layer_set))
    left_bottom = cast(Any, D << transistor(left_pull_down_config, layer_set))
    right_top = cast(Any, D << transistor(right_pull_up_config, layer_set))
    right_bottom = cast(Any, D << transistor(right_pull_down_config, layer_set))

    for ref in (left_top, left_bottom, right_top, right_bottom):
        ref.rotate(90)

    transistor_width = max(
        left_top.xsize,
        left_bottom.xsize,
        right_top.xsize,
        right_bottom.xsize,
    )
    inter_inverter_gap = config.inverter_gap_factor * max(
        left_pull_up_config.W_mesa,
        left_pull_down_config.W_mesa,
        right_pull_up_config.W_mesa,
        right_pull_down_config.W_mesa,
    )
    center_dx = transistor_width + inter_inverter_gap
    left_x = -center_dx / 2
    right_x = center_dx / 2

    left_top.center = (left_x, vertical_spacing / 2)
    left_bottom.center = (left_x, -vertical_spacing / 2)
    right_top.center = (right_x, vertical_spacing / 2)
    right_bottom.center = (right_x, -vertical_spacing / 2)

    left_top_anchor = rotated_transistor_anchors(left_top, left_pull_up_config)
    left_bottom_anchor = rotated_transistor_anchors(left_bottom, left_pull_down_config)
    right_top_anchor = rotated_transistor_anchors(right_top, right_pull_up_config)
    right_bottom_anchor = rotated_transistor_anchors(right_bottom, right_pull_down_config)

    top_mesa_y = max(
        left_top.y + left_pull_up_config.L_mesa / 2,
        right_top.y + right_pull_up_config.L_mesa / 2,
    )
    bottom_mesa_y = min(
        left_bottom.y - left_pull_down_config.L_mesa / 2,
        right_bottom.y - right_pull_down_config.L_mesa / 2,
    )
    top_mesa_clearance = config.supply_rail_margin_factor * max(
        left_pull_up_config.L_mesa,
        right_pull_up_config.L_mesa,
    )
    bottom_mesa_clearance = config.supply_rail_margin_factor * max(
        left_pull_down_config.L_mesa,
        right_pull_down_config.L_mesa,
    )
    vdd_y = top_mesa_y + top_mesa_clearance
    gnd_y = bottom_mesa_y - bottom_mesa_clearance
    rail_x1 = min(left_top_anchor.drain_center[0], left_bottom_anchor.source_center[0])
    rail_x2 = max(right_top_anchor.drain_center[0], right_bottom_anchor.source_center[0])

    _ = add_horizontal_trace(D, rail_x1, rail_x2, vdd_y, rail_width, metal_layer)
    _ = add_horizontal_trace(D, rail_x1, rail_x2, gnd_y, rail_width, metal_layer)

    if config.add_supply_pads:
        rail_mid_x = (rail_x1 + rail_x2) / 2
        vdd_pad = cast(
            Any,
            D << pg.rectangle(config.supply_pad_size, layer=metal_layer),
        )
        gnd_pad = cast(
            Any,
            D << pg.rectangle(config.supply_pad_size, layer=metal_layer),
        )
        vdd_pad.ymin = vdd_y - rail_width / 2
        vdd_pad.x = rail_mid_x
        gnd_pad.ymax = gnd_y + rail_width / 2
        gnd_pad.x = rail_mid_x
    else:
        vdd_pad = None
        gnd_pad = None

    for anchor in (left_top_anchor, right_top_anchor):
        _ = add_vertical_trace(
            D,
            x=anchor.drain_center[0],
            y1=anchor.drain_top_y,
            y2=vdd_y,
            width=wire_width,
            layer=metal_layer,
        )

    for anchor in (left_bottom_anchor, right_bottom_anchor):
        _ = add_vertical_trace(
            D,
            x=anchor.source_center[0],
            y1=anchor.source_bottom_y,
            y2=gnd_y,
            width=wire_width,
            layer=metal_layer,
        )

    vout_y = 0.0

    _ = add_vertical_trace(
        D,
        x=left_top_anchor.source_center[0],
        y1=left_top_anchor.source_bottom_y,
        y2=vout_y,
        width=wire_width,
        layer=metal_layer,
    )
    _ = add_vertical_trace(
        D,
        x=left_bottom_anchor.drain_center[0],
        y1=left_bottom_anchor.drain_top_y,
        y2=vout_y,
        width=wire_width,
        layer=metal_layer,
    )
    _ = add_vertical_trace(
        D,
        x=right_top_anchor.source_center[0],
        y1=right_top_anchor.source_bottom_y,
        y2=vout_y,
        width=wire_width,
        layer=metal_layer,
    )
    _ = add_vertical_trace(
        D,
        x=right_bottom_anchor.drain_center[0],
        y1=right_bottom_anchor.drain_top_y,
        y2=vout_y,
        width=wire_width,
        layer=metal_layer,
    )

    left_output_x = left_top_anchor.gate_left[0]
    right_output_right_x = right_top_anchor.gate_right[0]
    right_output_branch = (
        right_top_anchor.gate_left[0],
        vout_y,
    )

    _ = add_horizontal_trace(
        D,
        left_output_x,
        left_top_anchor.source_center[0],
        vout_y,
        wire_width,
        metal_layer,
    )
    _ = add_horizontal_trace(
        D,
        right_output_branch[0],
        right_output_right_x,
        vout_y,
        wire_width,
        metal_layer,
    )

    if config.left.mode == "depletion":
        _ = add_vertical_trace(
            D,
            x=left_top_anchor.gate_left[0],
            y1=left_top_anchor.gate_left[1],
            y2=vout_y,
            width=wire_width,
            layer=metal_layer,
        )
    else:
        _ = add_vertical_trace(
            D,
            x=left_top_anchor.gate_left[0],
            y1=left_top_anchor.gate_left[1],
            y2=vdd_y,
            width=wire_width,
            layer=metal_layer,
        )

    if config.right.mode == "depletion":
        _ = add_vertical_trace(
            D,
            x=right_top_anchor.gate_right[0],
            y1=right_top_anchor.gate_right[1],
            y2=vout_y,
            width=wire_width,
            layer=metal_layer,
        )
    else:
        _ = add_vertical_trace(
            D,
            x=right_top_anchor.gate_right[0],
            y1=right_top_anchor.gate_right[1],
            y2=vdd_y,
            width=wire_width,
            layer=metal_layer,
        )

    wraparound_drop = max(
        config.wraparound_drop_ratio_to_spacing * vertical_spacing,
        wire_width * 6,
    )
    wrap_left_offset = max(
        config.wraparound_left_ratio_to_gap * inter_inverter_gap,
        wire_width * 6,
    )
    wrap_right_offset = max(
        config.wraparound_right_ratio_to_gap * inter_inverter_gap,
        wire_width * 6,
    )
    feedback_y = gnd_y - wraparound_drop
    base_wrap_left_x = left_bottom_anchor.gate_left[0] - wrap_left_offset
    base_wrap_right_x = right_bottom_anchor.gate_right[0] + wrap_right_offset
    # if gnd_pad is not None:
    #     base_wrap_left_x = gnd_pad.xmin - (wire_width / 2) - config.wraparound_pad_clearance
    #     base_wrap_right_x = gnd_pad.xmax + (wire_width / 2) + config.wraparound_pad_clearance
    #     feedback_y = gnd_pad.ymin - (wire_width / 2) - config.wraparound_pad_clearance
    wrap_left_x = base_wrap_left_x
    wrap_right_x = base_wrap_right_x
    _ = add_horizontal_trace(
        D,
        left_output_x,
        wrap_left_x,
        vout_y,
        wire_width,
        metal_layer,
    )
    _ = add_vertical_trace(
        D,
        x=wrap_left_x,
        y1=vout_y,
        y2=feedback_y,
        width=wire_width,
        layer=metal_layer,
    )
    _ = add_horizontal_trace(
        D,
        wrap_left_x,
        wrap_right_x,
        feedback_y,
        wire_width,
        metal_layer,
    )
    _ = add_vertical_trace(
        D,
        x=wrap_right_x,
        y1=feedback_y,
        y2=right_bottom_anchor.gate_right[1],
        width=wire_width,
        layer=metal_layer,
    )
    _ = add_horizontal_trace(
        D,
        wrap_right_x,
        right_bottom_anchor.gate_right[0],
        right_bottom_anchor.gate_right[1],
        wire_width,
        metal_layer,
    )

    bridge_x = (right_top_anchor.gate_left[0] + left_bottom_anchor.gate_right[0]) / 2
    _ = add_horizontal_trace(
        D,
        right_top_anchor.gate_left[0],
        bridge_x,
        vout_y,
        wire_width,
        metal_layer,
    )
    _ = add_vertical_trace(
        D,
        x=bridge_x,
        y1=vout_y,
        y2=left_bottom_anchor.gate_right[1],
        width=wire_width,
        layer=metal_layer,
    )
    _ = add_horizontal_trace(
        D,
        bridge_x,
        left_bottom_anchor.gate_right[0],
        left_bottom_anchor.gate_right[1],
        wire_width,
        metal_layer,
    )

    if config.add_io_pads:
        left_vout_pad = cast(
            Any,
            D << pg.rectangle(config.io_pad_size, layer=metal_layer),
        )
        right_vout_pad = cast(
            Any,
            D << pg.rectangle(config.io_pad_size, layer=metal_layer),
        )

        left_vout_pad.xmax = base_wrap_left_x - (wire_width / 2) - config.io_pad_gap
        left_vout_pad.y = vout_y
        _ = add_horizontal_trace(
            D,
            left_vout_pad.xmax,
            left_output_x,
            vout_y,
            wire_width,
            metal_layer,
        )

        right_vout_pad.xmin = base_wrap_right_x + (wire_width / 2) + config.io_pad_gap
        right_vout_pad.y = vout_y
        _ = add_horizontal_trace(
            D,
            right_output_right_x,
            right_vout_pad.xmin,
            vout_y,
            wire_width,
            metal_layer,
        )
    else:
        left_vout_pad = None
        right_vout_pad = None

    wraparound_wire_length = (
        abs(left_output_x - wrap_left_x)
        + abs(vout_y - feedback_y)
        + abs(wrap_right_x - wrap_left_x)
        + abs(right_bottom_anchor.gate_right[1] - feedback_y)
        + abs(wrap_right_x - right_bottom_anchor.gate_right[0])
    )
    print(f"Wraparound wire length: {wraparound_wire_length:.2f} um")

    if config.add_text:
        add_labels(
            D,
            gate_layer,
            left_top_anchor,
            left_bottom_anchor,
            right_top_anchor,
            right_bottom_anchor,
            vdd_y,
            gnd_y,
            left_output_x,
            right_output_branch,
            vdd_pad=vdd_pad,
            gnd_pad=gnd_pad,
        )

    original_center = D.center
    D.move(-D.center)
    D.add_port(
        name="left_vout",
        midpoint=(left_output_x - original_center[0], vout_y - original_center[1]),
        width=int(wire_width),
        orientation=180,
    )
    D.add_port(
        name="right_vout",
        midpoint=(right_output_right_x - original_center[0], vout_y - original_center[1]),
        width=int(wire_width),
        orientation=0,
    )
    return D


if __name__ == "__main__":
    ls = default_layers()
    config = DoubleInverterConfig()
    W_mesa = 200.0
    config.left.pull_up = replace(config.left.pull_up, W_mesa=W_mesa)
    config.right.pull_up = replace(config.right.pull_up, W_mesa=W_mesa)

    config.add_io_pads = True
    config.add_supply_pads = True
    config.io_pad_gap = 20
    config.wraparound_pad_clearance = 200

    D = double_inverter(config, layer_set=ls)
    D.write_gds(
        "ITO-TFT-Double-Inverter.gds",
        unit=1e-6,
        precision=1e-9,
        auto_rename=True,
        max_cellname_length=28,
        cellname="top",
    )
