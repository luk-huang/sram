import phidl.geometry as pg
from phidl import Device, LayerSet
from phidl import quickplot as qp
from phidl import set_quickplot_options
from dataclasses import dataclass, field, replace

import numpy as np

from typing import Any, Optional, Tuple, cast, Literal

try:
    from .transistor import (
        TransistorConfig,
        transistor,
    )
except ImportError:
    from transistor import (  # type: ignore
        TransistorConfig,
        transistor,
    )


set_quickplot_options(blocking=True)


@dataclass
class InverterTransistorConfig:
    shared: TransistorConfig = field(
        default_factory=lambda: TransistorConfig(add_pads=False, show_text=False)
    )
    pull_up: TransistorConfig = field(
        default_factory=lambda: TransistorConfig(add_pads=False, show_text=False)
    )
    pull_down: TransistorConfig = field(
        default_factory=lambda: TransistorConfig(add_pads=False, show_text=False)
    )
    mode: Literal["depletion", "saturation"] = "depletion"


@dataclass
class InverterConfig:
    device_spacing: float = 150
    pad_size: Tuple[float, float] = (100, 100)
    add_pads: bool = False
    show_labels: bool = True
    wire_width: float = 5
    supply_wire_length: float = 40
    vin_wire_length: float = 60
    vout_wire_length: float = 70
    transistor: InverterTransistorConfig = field(
        default_factory=InverterTransistorConfig
    )


@dataclass
class InverterAnchors:
    gate_left: Tuple[float, float]
    gate_right: Tuple[float, float]
    source_center: Tuple[float, float]
    drain_center: Tuple[float, float]
    source_bottom_y: float
    drain_top_y: float


def default_layers() -> LayerSet:
    ls = LayerSet()
    ls.add_layer(
        name="gate",
        gds_layer=1,
        gds_datatype=0,
        description="tungsten gate",
        color=(0.6, 0.7, 0.9),
    )
    ls.add_layer(
        name="mesa",
        gds_layer=2,
        gds_datatype=0,
        description="ito mesa",
        color=(0.6, 0.2, 0.5),
    )
    ls.add_layer(
        name="sourcedrain",
        gds_layer=3,
        gds_datatype=0,
        description="nickel/gold source/drain",
        color=(0.5, 0.4, 0.4),
    )
    return ls


def merge_transistor_config(
    base_config: Optional[TransistorConfig] = None,
    transistor_kwargs: Optional[TransistorConfig] = None,
    *,
    layer_set: LayerSet,
) -> TransistorConfig:
    config = TransistorConfig()
    if base_config is not None:
        config = replace(config, **vars(base_config))
    if transistor_kwargs is not None:
        config = replace(config, **vars(transistor_kwargs))
    return config


def add_horizontal_trace(
    device: Device,
    x1: float,
    x2: float,
    y: float,
    width: float,
    layer: int,
    overlap_extension: Optional[float] = None,
) -> Any:
    extension = width / 2 if overlap_extension is None else overlap_extension
    x_min = min(x1, x2) - extension
    x_max = max(x1, x2) + extension
    trace = cast(Any, device << pg.rectangle((x_max - x_min, width), layer=layer))
    trace.center = ((x_min + x_max) / 2, y)
    return trace


def add_vertical_trace(
    device: Device,
    x: float,
    y1: float,
    y2: float,
    width: float,
    layer: int,
    overlap_extension: Optional[float] = None,
) -> Any:
    extension = width / 2 if overlap_extension is None else overlap_extension
    y_min = min(y1, y2) - extension
    y_max = max(y1, y2) + extension
    trace = cast(Any, device << pg.rectangle((width, y_max - y_min), layer=layer))
    trace.center = (x, (y_min + y_max) / 2)
    return trace


def add_contact_bridge(
    device: Device,
    center: Tuple[float, float],
    size: Tuple[float, float],
    gate_layer: int,
    metal_layer: int,
) -> None:
    gate_contact = cast(Any, device << pg.rectangle(size, layer=gate_layer))
    metal_contact = cast(Any, device << pg.rectangle(size, layer=metal_layer))
    gate_contact.center = center
    metal_contact.center = center


def rotated_transistor_anchors(ref: Any, config: TransistorConfig) -> InverterAnchors:
    terminal_length = ((config.L_mesa - config.L_gate) / 2) + 5
    gate_length = config.W_mesa + 20
    terminal_offset = (config.L_gate / 2) + (terminal_length / 2)

    gate_left = (ref.x - gate_length / 2, ref.y)
    gate_right = (ref.x + gate_length / 2, ref.y)
    source_center = (ref.x, ref.y - terminal_offset)
    drain_center = (ref.x, ref.y + terminal_offset)

    return InverterAnchors(
        gate_left=gate_left,
        gate_right=gate_right,
        source_center=source_center,
        drain_center=drain_center,
        source_bottom_y=source_center[1] - terminal_length / 2,
        drain_top_y=drain_center[1] + terminal_length / 2,
    )


def inverter(
    inverter_config: InverterConfig,
    layer_set: Optional[LayerSet] = None,
    add_text: Optional[bool] = None,
) -> Device:
    """
    Inverter Diagram: 

    VDD (Supply Rail)
        |
      [   ] <--- PULL-UP ELEMENT (LOAD)
        |          (Transistor Acts like a Resistor)
        |
        +-------> VOUT (Logic Output)
        |
      |   | <--- PULL-DOWN ELEMENT (DRIVER)
      |   |        (Transistor Switches OFF/ON based on Input)
        |
       GND (Ground Rail)


    Pull Up Transistor (Saturation Mode):

        V_DD (Power)
            |
    +-------*------- Drain
    |       |
    |     __|__
    |    |     |
    +----|-- Gate
         |_____|
            |
            *------- Source
            |
        V_out (Output)

    Pull Up Transistor (Depletion Mode):

        V_DD (Power)
            |
            *- Drain
            |
          __|__
         |     |
    +----|-- Gate
    |    |_____|
    |       |
    +-------*------- Source
            |
        V_out (Output)
    """
    if layer_set is None:
        layer_set = default_layers()

    pad_size = inverter_config.pad_size
    add_pads = inverter_config.add_pads
    show_labels = inverter_config.show_labels if add_text is None else add_text
    wire_width = inverter_config.wire_width
    supply_wire_length = inverter_config.supply_wire_length
    vin_wire_length = inverter_config.vin_wire_length
    vout_wire_length = inverter_config.vout_wire_length
    transistor_section = inverter_config.transistor
    transistor_config = transistor_section.shared
    pull_up_transistor_kwargs = transistor_section.pull_up
    pull_down_transistor_kwargs = transistor_section.pull_down
    mode = transistor_section.mode

    inverter = Device("INVERTER")

    pull_up_config = merge_transistor_config(
        transistor_config,
        pull_up_transistor_kwargs,
        layer_set=layer_set,
    )
    pull_down_config = merge_transistor_config(
        transistor_config,
        pull_down_transistor_kwargs,
        layer_set=layer_set,
    )
    pull_up_config = replace(pull_up_config, add_pads=False, show_text=False)
    pull_down_config = replace(pull_down_config, add_pads=False, show_text=False)
    device_spacing = 5 * max(pull_up_config.L_mesa, pull_down_config.L_mesa)

    pull_up_dev = transistor(config=pull_up_config, layer_set=layer_set)
    pull_down_dev = transistor(config=pull_down_config, layer_set=layer_set)

    pull_up = cast(Any, inverter << pull_up_dev)
    pull_down = cast(Any, inverter << pull_down_dev)
    pull_up.rotate(90)
    pull_down.rotate(90)

    pull_up.move((0, device_spacing / 2))
    pull_down.move((0, -device_spacing / 2))

    gate_layer = layer_set["gate"].gds_layer
    metal_layer = layer_set["sourcedrain"].gds_layer

    pull_up_anchor = rotated_transistor_anchors(pull_up, pull_up_config)
    pull_down_anchor = rotated_transistor_anchors(pull_down, pull_down_config)

    vdd_y = pull_up_anchor.drain_top_y + supply_wire_length
    gnd_y = pull_down_anchor.source_bottom_y - supply_wire_length
    vout_y = 0.0

    _ = add_vertical_trace(
        inverter,
        x=pull_up_anchor.drain_center[0],
        y1=pull_up_anchor.drain_top_y,
        y2=vdd_y,
        width=wire_width,
        layer=metal_layer,
    )
    _ = add_vertical_trace(
        inverter,
        x=pull_up_anchor.source_center[0],
        y1=pull_up_anchor.source_bottom_y,
        y2=vout_y,
        width=wire_width,
        layer=metal_layer,
    )
    _ = add_vertical_trace(
        inverter,
        x=pull_down_anchor.drain_center[0],
        y1=pull_down_anchor.drain_top_y,
        y2=vout_y,
        width=wire_width,
        layer=metal_layer,
    )
    _ = add_vertical_trace(
        inverter,
        x=pull_down_anchor.source_center[0],
        y1=pull_down_anchor.source_bottom_y,
        y2=gnd_y,
        width=wire_width,
        layer=metal_layer,
    )

    top_gate_bridge = (
        pull_up_anchor.gate_left[0] + wire_width / 2,
        pull_up_anchor.gate_left[1],
    )
    bottom_gate_bridge = (
        pull_down_anchor.gate_left[0] + wire_width / 2,
        pull_down_anchor.gate_left[1],
    )

    vin_x = bottom_gate_bridge[0] - vin_wire_length
    _ = add_horizontal_trace(
        inverter,
        x1=vin_x,
        x2=bottom_gate_bridge[0],
        y=bottom_gate_bridge[1],
        width=wire_width,
        layer=metal_layer,
    )

    if mode == "saturation":
        _ = add_vertical_trace(
            inverter,
            x=top_gate_bridge[0],
            y1=top_gate_bridge[1],
            y2=vdd_y,
            width=wire_width,
            layer=metal_layer,
        )
        vout_x1 = pull_up_anchor.source_center[0]
    elif mode == "depletion":
        _ = add_vertical_trace(
            inverter,
            x=top_gate_bridge[0],
            y1=top_gate_bridge[1],
            y2=vout_y,
            width=wire_width,
            layer=metal_layer,
        )
        vout_x1 = top_gate_bridge[0]
    else:
        raise ValueError("mode must be 'depletion' or 'saturation'")

    vout_x2 = pull_up_anchor.source_center[0] + vout_wire_length
    _ = add_horizontal_trace(
        inverter,
        x1=vout_x1,
        x2=vout_x2,
        y=vout_y,
        width=wire_width,
        layer=metal_layer,
    )

    if add_pads:
        vin_pad = cast(Any, inverter << pg.rectangle(pad_size, layer=metal_layer))
        vout_pad = cast(Any, inverter << pg.rectangle(pad_size, layer=metal_layer))
        vdd_pad = cast(Any, inverter << pg.rectangle(pad_size, layer=metal_layer))
        gnd_pad = cast(Any, inverter << pg.rectangle(pad_size, layer=metal_layer))

        vin_pad.center = (vin_x - pad_size[0] / 2 - 20, bottom_gate_bridge[1])
        vout_pad.center = (vout_x2 + pad_size[0] / 2 + 20, vout_y)
        vdd_pad.center = (0, vdd_y + pad_size[1] / 2 + 20)
        gnd_pad.center = (0, gnd_y - pad_size[1] / 2 - 20)

        _ = add_horizontal_trace(
            inverter,
            x1=vin_pad.xmax,
            x2=vin_x,
            y=bottom_gate_bridge[1],
            width=wire_width,
            layer=metal_layer,
        )
        _ = add_horizontal_trace(
            inverter,
            x1=vout_x2,
            x2=vout_pad.xmin,
            y=vout_y,
            width=wire_width,
            layer=metal_layer,
        )
        _ = add_vertical_trace(
            inverter,
            x=0,
            y1=vdd_y,
            y2=vdd_pad.ymin,
            width=wire_width,
            layer=metal_layer,
        )
        _ = add_vertical_trace(
            inverter,
            x=0,
            y1=gnd_pad.ymax,
            y2=gnd_y,
            width=wire_width,
            layer=metal_layer,
        )
    else:
        vin_pad = None
        vout_pad = None
        vdd_pad = None
        gnd_pad = None

    if show_labels:
        label_layer = layer_set["gate"].gds_layer
        vdd_label = cast(Any, inverter << pg.text("V_DD", size=10, layer=label_layer))
        gnd_label = cast(Any, inverter << pg.text("V_ground", size=10, layer=label_layer))
        vin_label = cast(Any, inverter << pg.text("V_in", size=10, layer=label_layer))
        vout_label = cast(Any, inverter << pg.text("V_out", size=10, layer=label_layer))

        if add_pads and vdd_pad is not None:
            vdd_label.center = (
                vdd_pad.xmin - vdd_label.xsize / 2 - 10,
                vdd_pad.y,
            )
        else:
            vdd_label.center = (0, vdd_y + 12)

        if add_pads and gnd_pad is not None:
            gnd_label.center = (
                gnd_pad.xmin - gnd_label.xsize / 2 - 10,
                gnd_pad.y,
            )
        else:
            gnd_label.center = (0, gnd_y - 12)

        if add_pads and vin_pad is not None:
            vin_label.center = (
                vin_pad.x,
                vin_pad.ymax + vin_label.ysize / 2 + 10,
            )
        else:
            vin_label.center = (vin_x - 30, bottom_gate_bridge[1])

        if add_pads and vout_pad is not None:
            vout_label.center = (
                vout_pad.x,
                vout_pad.ymax + vout_label.ysize / 2 + 10,
            )
        else:
            vout_label.center = (vout_x2 + 35, vout_y - 18)

        pull_up_dims = cast(
            Any,
            inverter << pg.text(
                (
                    f"Pull-up\n"
                    f"L_mesa={pull_up_config.L_mesa}\n"
                    f"W_mesa={pull_up_config.W_mesa}\n"
                    f"L_gate={pull_up_config.L_gate}\n"
                    f"L_ov={pull_up_config.L_overlap}"
                ),
                size=6,
                layer=label_layer,
            ),
        )
        pull_down_dims = cast(
            Any,
            inverter << pg.text(
                (
                    f"Pull-down\n"
                    f"L_mesa={pull_down_config.L_mesa}\n"
                    f"W_mesa={pull_down_config.W_mesa}\n"
                    f"L_gate={pull_down_config.L_gate}\n"
                    f"L_ov={pull_down_config.L_overlap}"
                ),
                size=6,
                layer=label_layer,
            ),
        )

        pull_up_dims.center = (vout_x2 + 165, pull_up.y + 10)
        pull_down_dims.center = (vout_x2 + 175, pull_down.y - 10)

    inverter.move(-inverter.center)
    return inverter


if __name__ == "__main__":
    ls = default_layers()
    build_mode: Literal["depletion", "saturation"] = "depletion"
    add_pads = True

    D = inverter(
        InverterConfig(
            transistor=InverterTransistorConfig(mode=build_mode),
            add_pads=add_pads,
        ),
        layer_set=ls,
    )
    D.write_gds(
        f"ITO-TFT-{build_mode.capitalize()}-Mode-Inverter.gds",
        unit=1e-6,
        precision=1e-9,
        auto_rename=True,
        max_cellname_length=28,
        cellname="top",
    )