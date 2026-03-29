import math
import phidl.geometry as pg
from phidl import Device, LayerSet
from phidl import set_quickplot_options
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

from typing import Any, Optional, Tuple, cast
from transistor import TransistorConfig, transistor, default_layers
from double_inverter import DoubleInverterConfig, double_inverter
from inverter import (
    add_horizontal_trace,
    add_vertical_trace,
    merge_transistor_config,
    rotated_transistor_anchors,
)



set_quickplot_options(blocking=True)


@dataclass
class AccessTransistorAnchors:
    gate_center: Tuple[float, float]
    gate_top_y: float
    source_center: Tuple[float, float]
    drain_center: Tuple[float, float]
    source_left_x: float
    drain_right_x: float


@dataclass
class DoubleInverterNodes:
    left_storage_node: Tuple[float, float]
    right_storage_node: Tuple[float, float]
    top_supply_y: float
    bottom_supply_y: float
    wrap_left_x: float
    wrap_right_x: float
    transistor_mid_y: float
    gate_mid_y: float
    vout_y: float


@dataclass
class SRAMConfig:
    double_inverter: DoubleInverterConfig = field(
        default_factory=lambda: DoubleInverterConfig(
            add_io_pads=False,
            add_text=False,
            add_supply_pads=True,
        )
    )
    access_transistor: TransistorConfig = field(
        default_factory=lambda: TransistorConfig(
            add_pads=False,
            show_text=False,
        )
    )
    wl_pad_size: Tuple[float, float] = (100, 100)
    wl_pad_gap: float = 10
    wl_side_margin: float = 10
    bitline_pad_size: Tuple[float, float] = (100, 100)
    bitline_pad_gap: float = 20
    wl_height_margin: float = 10
    add_text: bool = True


def _bbox_union(
    bbox_a: Tuple[float, float, float, float],
    bbox_b: Tuple[float, float, float, float],
) -> Tuple[float, float, float, float]:
    return (
        min(bbox_a[0], bbox_b[0]),
        min(bbox_a[1], bbox_b[1]),
        max(bbox_a[2], bbox_b[2]),
        max(bbox_a[3], bbox_b[3]),
    )


def _horizontal_bbox(
    x1: float,
    x2: float,
    y: float,
    width: float,
) -> Tuple[float, float, float, float]:
    ext = width / 2
    return (min(x1, x2) - ext, y - ext, max(x1, x2) + ext, y + ext)


def _vertical_bbox(
    x: float,
    y1: float,
    y2: float,
    width: float,
) -> Tuple[float, float, float, float]:
    ext = width / 2
    return (x - ext, min(y1, y2) - ext, x + ext, max(y1, y2) + ext)


def _rotated_ref_size(device: Device) -> Tuple[float, float]:
    temp = Device("tmp")
    ref = cast(Any, temp << device)
    ref.rotate(90)
    return ref.xsize, ref.ysize


def _unrotated_access_anchors(
    center: Tuple[float, float],
    config: TransistorConfig,
) -> AccessTransistorAnchors:
    gate_width = config.L_gate + 2 * config.L_overlap
    gate_height = config.W_mesa + 20
    terminal_width = ((config.L_mesa - config.L_gate) / 2) + 5
    terminal_x_offset = (gate_width + terminal_width) / 2 - config.L_overlap

    source_center = (center[0] - terminal_x_offset, center[1])
    drain_center = (center[0] + terminal_x_offset, center[1])

    return AccessTransistorAnchors(
        gate_center=center,
        gate_top_y=center[1] + gate_height / 2,
        source_center=source_center,
        drain_center=drain_center,
        source_left_x=source_center[0] - terminal_width / 2,
        drain_right_x=drain_center[0] + terminal_width / 2,
    )


def _double_inverter_nodes(
    config: DoubleInverterConfig,
    layer_set: LayerSet,
) -> DoubleInverterNodes:
    wire_width = config.wire_width
    rail_width = config.rail_width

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

    left_top_dev = transistor(left_pull_up_config, layer_set)
    left_bottom_dev = transistor(left_pull_down_config, layer_set)
    right_top_dev = transistor(right_pull_up_config, layer_set)
    right_bottom_dev = transistor(right_pull_down_config, layer_set)

    left_top_size = _rotated_ref_size(left_top_dev)
    left_bottom_size = _rotated_ref_size(left_bottom_dev)
    right_top_size = _rotated_ref_size(right_top_dev)
    right_bottom_size = _rotated_ref_size(right_bottom_dev)

    vertical_spacing = config.device_spacing_factor * max(
        left_pull_up_config.L_mesa,
        left_pull_down_config.L_mesa,
        right_pull_up_config.L_mesa,
        right_pull_down_config.L_mesa,
    )
    transistor_width = max(
        left_top_size[0],
        left_bottom_size[0],
        right_top_size[0],
        right_bottom_size[0],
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

    left_top_center = (left_x, vertical_spacing / 2)
    left_bottom_center = (left_x, -vertical_spacing / 2)
    right_top_center = (right_x, vertical_spacing / 2)
    right_bottom_center = (right_x, -vertical_spacing / 2)

    left_top_anchor = rotated_transistor_anchors(SimpleNamespace(x=left_x, y=vertical_spacing / 2), left_pull_up_config)
    left_bottom_anchor = rotated_transistor_anchors(SimpleNamespace(x=left_x, y=-vertical_spacing / 2), left_pull_down_config)
    right_top_anchor = rotated_transistor_anchors(SimpleNamespace(x=right_x, y=vertical_spacing / 2), right_pull_up_config)
    right_bottom_anchor = rotated_transistor_anchors(SimpleNamespace(x=right_x, y=-vertical_spacing / 2), right_pull_down_config)

    top_mesa_y = max(
        left_top_center[1] + left_pull_up_config.L_mesa / 2,
        right_top_center[1] + right_pull_up_config.L_mesa / 2,
    )
    bottom_mesa_y = min(
        left_bottom_center[1] - left_pull_down_config.L_mesa / 2,
        right_bottom_center[1] - right_pull_down_config.L_mesa / 2,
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

    left_output_x = left_top_anchor.gate_left[0]
    right_output_right_x = right_top_anchor.gate_right[0]
    right_output_branch = (right_top_anchor.gate_left[0], 0.0)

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
    wrap_left_x = left_bottom_anchor.gate_left[0] - wrap_left_offset
    wrap_right_x = right_bottom_anchor.gate_right[0] + wrap_right_offset

    bbox = (
        left_top_center[0] - left_top_size[0] / 2,
        left_top_center[1] - left_top_size[1] / 2,
        left_top_center[0] + left_top_size[0] / 2,
        left_top_center[1] + left_top_size[1] / 2,
    )
    for center, size in (
        (left_bottom_center, left_bottom_size),
        (right_top_center, right_top_size),
        (right_bottom_center, right_bottom_size),
    ):
        bbox = _bbox_union(
            bbox,
            (
                center[0] - size[0] / 2,
                center[1] - size[1] / 2,
                center[0] + size[0] / 2,
                center[1] + size[1] / 2,
            ),
        )

    bbox = _bbox_union(bbox, _horizontal_bbox(rail_x1, rail_x2, vdd_y, rail_width))
    bbox = _bbox_union(bbox, _horizontal_bbox(rail_x1, rail_x2, gnd_y, rail_width))

    if config.add_supply_pads:
        rail_mid_x = (rail_x1 + rail_x2) / 2
        vdd_pad_h = config.supply_pad_size[1]
        gnd_pad_h = config.supply_pad_size[1]
        bbox = _bbox_union(
            bbox,
            (
                rail_mid_x - config.supply_pad_size[0] / 2,
                vdd_y - rail_width / 2,
                rail_mid_x + config.supply_pad_size[0] / 2,
                vdd_y - rail_width / 2 + vdd_pad_h,
            ),
        )
        bbox = _bbox_union(
            bbox,
            (
                rail_mid_x - config.supply_pad_size[0] / 2,
                gnd_y + rail_width / 2 - gnd_pad_h,
                rail_mid_x + config.supply_pad_size[0] / 2,
                gnd_y + rail_width / 2,
            ),
        )

    for anchor in (left_top_anchor, right_top_anchor):
        bbox = _bbox_union(bbox, _vertical_bbox(anchor.drain_center[0], anchor.drain_top_y, vdd_y, wire_width))
    for anchor in (left_bottom_anchor, right_bottom_anchor):
        bbox = _bbox_union(bbox, _vertical_bbox(anchor.source_center[0], anchor.source_bottom_y, gnd_y, wire_width))
    for anchor in (left_top_anchor, left_bottom_anchor, right_top_anchor, right_bottom_anchor):
        end_y = 0.0
        start_y = anchor.source_bottom_y if anchor in (left_top_anchor, right_top_anchor) else anchor.drain_top_y
        bbox = _bbox_union(bbox, _vertical_bbox(anchor.source_center[0] if anchor in (left_top_anchor, right_top_anchor) else anchor.drain_center[0], start_y, end_y, wire_width))

    bbox = _bbox_union(bbox, _horizontal_bbox(left_output_x, left_top_anchor.source_center[0], 0.0, wire_width))
    bbox = _bbox_union(bbox, _horizontal_bbox(right_output_branch[0], right_output_right_x, 0.0, wire_width))
    bbox = _bbox_union(bbox, _vertical_bbox(left_top_anchor.gate_left[0], left_top_anchor.gate_left[1], 0.0 if config.left.mode == "depletion" else vdd_y, wire_width))
    bbox = _bbox_union(bbox, _vertical_bbox(right_top_anchor.gate_right[0], right_top_anchor.gate_right[1], 0.0 if config.right.mode == "depletion" else vdd_y, wire_width))
    bbox = _bbox_union(bbox, _horizontal_bbox(left_output_x, wrap_left_x, 0.0, wire_width))
    bbox = _bbox_union(bbox, _vertical_bbox(wrap_left_x, 0.0, feedback_y, wire_width))
    bbox = _bbox_union(bbox, _horizontal_bbox(wrap_left_x, wrap_right_x, feedback_y, wire_width))
    bbox = _bbox_union(bbox, _vertical_bbox(wrap_right_x, feedback_y, right_bottom_anchor.gate_right[1], wire_width))
    bbox = _bbox_union(bbox, _horizontal_bbox(wrap_right_x, right_bottom_anchor.gate_right[0], right_bottom_anchor.gate_right[1], wire_width))

    diagonal = Device("diag")
    diagonal_ref = cast(
        Any,
        diagonal
        << pg.rectangle(
            (
                math.hypot(
                    left_bottom_anchor.gate_right[0] - right_top_anchor.gate_left[0],
                    left_bottom_anchor.gate_right[1] - 0.0,
                )
                + wire_width,
                wire_width,
            ),
            layer=layer_set["sourcedrain"].gds_layer,
        )
    )
    diagonal_ref.rotate(
        math.degrees(
            math.atan2(
                left_bottom_anchor.gate_right[1] - 0.0,
                left_bottom_anchor.gate_right[0] - right_top_anchor.gate_left[0],
            )
        )
    )
    diagonal_ref.center = (
        (right_top_anchor.gate_left[0] + left_bottom_anchor.gate_right[0]) / 2,
        left_bottom_anchor.gate_right[1] / 2,
    )
    bbox = _bbox_union(bbox, (diagonal_ref.xmin, diagonal_ref.ymin, diagonal_ref.xmax, diagonal_ref.ymax))

    center_shift = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)

    return DoubleInverterNodes(
        left_storage_node=(left_output_x - center_shift[0], -center_shift[1]),
        right_storage_node=(right_output_right_x - center_shift[0], -center_shift[1]),
        top_supply_y=vdd_y - center_shift[1],
        bottom_supply_y=gnd_y - center_shift[1],
        wrap_left_x=wrap_left_x - center_shift[0],
        wrap_right_x=wrap_right_x - center_shift[0],
        transistor_mid_y=-center_shift[1],
        gate_mid_y=((left_top_anchor.gate_left[1] + left_bottom_anchor.gate_right[1]) / 2) - center_shift[1],
        vout_y=-center_shift[1],
    )


def sram(
    config: SRAMConfig = SRAMConfig(),
    layer_set: Optional[LayerSet] = None,
) -> Device:
    if layer_set is None:
        layer_set = default_layers()

    metal_layer = layer_set["sourcedrain"].gds_layer
    gate_layer = layer_set["gate"].gds_layer

    top = Device("SRAM")

    di_config = replace(
        config.double_inverter,
        add_io_pads=False,
        add_text=False,
        add_supply_pads=True,
    )
    di_nodes = _double_inverter_nodes(di_config, layer_set)
    di_dev = double_inverter(di_config, layer_set=layer_set)
    di_ref = cast(Any, top << di_dev)
    left_vout_x = di_ref.ports["left_vout"].midpoint[0]
    right_vout_x = di_ref.ports["right_vout"].midpoint[0]

    access_config = replace(config.access_transistor, add_pads=False, show_text=False)
    access_dev = transistor(access_config, layer_set=layer_set)

    access_gate_width = access_config.L_gate + 2 * access_config.L_overlap
    access_terminal_width = ((access_config.L_mesa - access_config.L_gate) / 2) + 5
    access_offset = (access_gate_width + access_terminal_width) / 2 - access_config.L_overlap
    access_dev_bbox = (access_dev.xmin, access_dev.ymin, access_dev.xmax, access_dev.ymax)
    access_half_width = (access_dev_bbox[2] - access_dev_bbox[0]) / 2
    access_outer_gap = 80
    access_wire_y = (
        di_ref.ports["left_vout"].midpoint[1] + di_ref.ports["right_vout"].midpoint[1]
    ) / 2

    left_access_center = (
        di_nodes.wrap_left_x - access_half_width - access_outer_gap,
        access_wire_y,
    )
    right_access_center = (
        di_nodes.wrap_right_x + access_half_width + access_outer_gap,
        access_wire_y,
    )

    left_access_ref = cast(Any, top << access_dev)
    right_access_ref = cast(Any, top << access_dev)
    left_access_ref.center = left_access_center
    right_access_ref.center = right_access_center

    left_access = _unrotated_access_anchors(left_access_center, access_config)
    right_access = _unrotated_access_anchors(right_access_center, access_config)

    # Connect the storage nodes to the inner access transistor terminals.
    _ = add_horizontal_trace(
        top,
        left_access.drain_center[0],
        left_vout_x,
        access_wire_y,
        di_config.wire_width,
        metal_layer,
    )
    _ = add_horizontal_trace(
        top,
        right_vout_x,
        right_access.source_center[0],
        access_wire_y,
        di_config.wire_width,
        metal_layer,
    )

    # Word line gate routing and pad.
    wl_y = max(left_access.gate_top_y, right_access.gate_top_y) + config.wl_height_margin
    if di_config.add_supply_pads:
        vdd_pad_top_y = (
            di_nodes.top_supply_y
            - di_config.rail_width / 2
            + di_config.supply_pad_size[1]
        )
        wl_y = max(wl_y, vdd_pad_top_y + config.wl_height_margin)
    wl_pad = cast(Any, top << pg.rectangle(config.wl_pad_size, layer=metal_layer))
    wl_pad.center = (
        (left_access.gate_center[0] + right_access.gate_center[0]) / 2,
        wl_y + (di_config.wire_width / 2) + config.wl_pad_size[1] / 2 + config.wl_pad_gap,
    )
    wl_left_x = left_access.gate_center[0]
    wl_right_x = right_access.gate_center[0]
    _ = add_horizontal_trace(
        top,
        wl_left_x,
        wl_right_x,
        wl_y,
        di_config.wire_width,
        metal_layer,
    )
    _ = add_vertical_trace(
        top,
        x=wl_pad.x,
        y1=wl_y,
        y2=wl_pad.ymin,
        width=di_config.wire_width,
        layer=metal_layer,
    )
    _ = add_vertical_trace(
        top,
        x=wl_left_x,
        y1=left_access.gate_top_y,
        y2=wl_y,
        width=di_config.wire_width,
        layer=metal_layer,
    )
    _ = add_vertical_trace(
        top,
        x=wl_right_x,
        y1=right_access.gate_top_y,
        y2=wl_y,
        width=di_config.wire_width,
        layer=metal_layer,
    )
    _ = add_horizontal_trace(
        top,
        left_access.gate_center[0],
        wl_left_x,
        left_access.gate_top_y,
        di_config.wire_width,
        metal_layer,
    )
    _ = add_horizontal_trace(
        top,
        right_access.gate_center[0],
        wl_right_x,
        right_access.gate_top_y,
        di_config.wire_width,
        metal_layer,
    )

    # Bitline and bitline-bar pads.
    bl_pad = cast(Any, top << pg.rectangle(config.bitline_pad_size, layer=metal_layer))
    blb_pad = cast(Any, top << pg.rectangle(config.bitline_pad_size, layer=metal_layer))
    bl_pad.center = (
        left_access.source_left_x - config.bitline_pad_gap - config.bitline_pad_size[0] / 2,
        left_access.source_center[1],
    )
    blb_pad.center = (
        right_access.drain_right_x + config.bitline_pad_gap + config.bitline_pad_size[0] / 2,
        right_access.drain_center[1],
    )
    _ = add_horizontal_trace(
        top,
        bl_pad.xmax,
        left_access.source_left_x,
        left_access.source_center[1],
        di_config.wire_width,
        metal_layer,
    )
    _ = add_horizontal_trace(
        top,
        right_access.drain_right_x,
        blb_pad.xmin,
        right_access.drain_center[1],
        di_config.wire_width,
        metal_layer,
    )

    if config.add_text:
        wl_label = cast(Any, top << pg.text("WL", size=18, layer=gate_layer))
        bl_label = cast(Any, top << pg.text("BL", size=18, layer=gate_layer))
        blb_label = cast(Any, top << pg.text("BLB", size=18, layer=gate_layer))

        wl_label.center = (wl_pad.x, wl_pad.ymax + wl_label.ysize / 2 + 10)
        bl_label.center = (bl_pad.xmin - bl_label.xsize / 2 - 10, bl_pad.y)
        blb_label.center = (blb_pad.xmax + blb_label.xsize / 2 + 10, blb_pad.y)

    top.move(-top.center)
    return top


if __name__ == "__main__":
    ls = default_layers()
    D = sram(layer_set=ls)
    D.write_gds(
        "ITO-TFT-SRAM.gds",
        unit=1e-6,
        precision=1e-9,
        auto_rename=True,
        max_cellname_length=28,
        cellname="top",
    )
