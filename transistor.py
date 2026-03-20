import phidl.geometry as pg
from phidl import Device, LayerSet
from phidl import quickplot as qp
from phidl import set_quickplot_options
from dataclasses import dataclass


import numpy as np
setattr(np, "object", object)

from typing import Any, Optional, Tuple, List, cast

set_quickplot_options(blocking=True)


@dataclass
class TransistorConfig:
    """
    L_mesa (float): length of channel mesa 
    L_gate (float): length of gate. if 0, does not construct a gate
    L_overlap (float): length of overlap between gate and source/drain
    W_mesa (float): width of channel mesa / gate width 
    W_contact (float): width of source/drain contacts
    cover_bottom (bool): if True, include a pad on sourcedrain layer that overlaps gate layer
    layer_set (LayerSet): layers
    pad_size (tuple(float,float)): pad length and width
    """
    L_mesa: float = 8.0
    L_gate: float = 2.0
    L_overlap: float = 2.0
    W_mesa: float = 12.0
    W_contact: float = 5.0
    cover_bottom: bool = True
    add_pads: bool = True
    pad_size: Tuple[float, float] = (100.0, 100.0)
    show_text: bool = True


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


def add_locator_frame(
    device: Device,
    layer: int,
    margin: float = 100,
    line_width: float = 10,
) -> Device:
    """Wrap a device with a large rectangular locator frame."""

    framed = Device(f"{device.name}_WITH_FRAME")
    device_ref = cast(Any, framed << device)

    outer = pg.rectangle(
        (
            device_ref.xsize + 2 * margin + line_width,
            device_ref.ysize + 2 * margin + line_width,
        ),
        layer=layer,
    )
    inner = pg.rectangle(
        (
            device_ref.xsize + 2 * margin - line_width,
            device_ref.ysize + 2 * margin - line_width,
        ),
        layer=layer,
    )
    outer.move(-outer.center)
    inner.move(-inner.center)
    frame = pg.boolean(outer, inner, operation="A-B", layer=layer)
    frame.move(device_ref.center - frame.center)
    _ = framed << frame

    return framed


def transistor(
    config: TransistorConfig,
    layer_set: Optional[LayerSet] = None,
) -> Device:
    """Creates a transistor with pads.

    Parameters: 
        TransistorConfig
        layer_set

    Returns:
        Device: the created transistor
    """

    if layer_set is None:
        layer_set = LayerSet()
    layer_set = cast(LayerSet, layer_set)

    L_mesa = config.L_mesa
    L_gate = config.L_gate
    L_overlap = config.L_overlap
    W_mesa = config.W_mesa
    W_contact = config.W_contact
    cover_bottom = config.cover_bottom
    pad_size = config.pad_size
    show_text = config.show_text

    TRANSISTOR = Device(
        f"TRANSISTOR({L_mesa},{L_gate},{L_overlap},{W_mesa},{W_contact})"
    )

    # create transistor core
    mesa = pg.rectangle((L_mesa, W_mesa), layer=layer_set["mesa"].gds_layer)
    if L_gate != 0:
        gate = pg.rectangle(
            (L_gate + 2 * L_overlap, W_mesa + 20), layer=layer_set["gate"].gds_layer
        )
    else:
        # dummy device that is used as a reference point/location
        gate = pg.rectangle((L_mesa, W_mesa + 20), layer=layer_set["gate"].gds_layer)
    #Source and drain contact should be more narrow than mesa width to avoid being shorted
    source = pg.rectangle(
        ((L_mesa - L_gate) / 2 + 5, W_mesa-6), layer=layer_set["sourcedrain"].gds_layer
    )
    drain = pg.rectangle(
        ((L_mesa - L_gate) / 2 + 5, W_mesa-6), layer=layer_set["sourcedrain"].gds_layer
    )
    mesa.move(-mesa.center)
    gate.move(-gate.center)
    source.move((gate.xmin - source.xmax + L_overlap, gate.y - source.y))
    drain.move((gate.xmax - drain.xmin - L_overlap, gate.y - drain.y))
    if L_gate != 0:
        _ = TRANSISTOR << gate
    _ = TRANSISTOR << source
    _ = TRANSISTOR << drain
    _ = TRANSISTOR << mesa

    gate_pad = None
    source_pad = None
    drain_pad = None

    if config.add_pads:
        # add pads
        gate_pad = pg.rectangle(pad_size, layer=layer_set["gate"].gds_layer)

        gate_via = pg.rectangle(
            (pad_size[0], pad_size[1]), layer=layer_set["sourcedrain"].gds_layer
        )

        if cover_bottom:
            gate_via_cover = pg.rectangle(
                (pad_size[0] + 2, pad_size[1] + 2), layer=layer_set["sourcedrain"].gds_layer
            )
            gate_via_conn = pg.rectangle(
                (L_gate + 2 * L_overlap + 2, 2), layer=layer_set["sourcedrain"].gds_layer
            )
        source_pad = pg.rectangle(pad_size, layer=layer_set["sourcedrain"].gds_layer)
        drain_pad = pg.rectangle(pad_size, layer=layer_set["sourcedrain"].gds_layer)
        gate_pad.move((gate.xmax - gate_pad.xmax, gate.ymax - gate_pad.ymin))
        gate_via.move(gate_pad.center - gate_via.center)
        source_pad.move((source.xmin - source_pad.xmax, source.ymax - source_pad.ymax))
        drain_pad.move((drain.xmax - drain_pad.xmin, drain.ymax - drain_pad.ymax))

        if cover_bottom:
            gate_via_cover.move(gate_pad.center - gate_via_cover.center)
            gate_via_conn.move((gate.x - gate_via_conn.x, gate.ymax - gate_via_conn.ymax))
        if L_gate != 0:
            _ = TRANSISTOR << gate_pad
            _ = TRANSISTOR << gate_via
            if cover_bottom:
                _ = TRANSISTOR << gate_via_cover
                _ = TRANSISTOR << gate_via_conn
        _ = TRANSISTOR << source_pad
        _ = TRANSISTOR << drain_pad
    
    # add text
    if show_text:
        if L_gate != 0:
            text = pg.text(
                f"W/Lg/Lov\n{W_mesa}/{L_gate}/{L_overlap}",
                layer=layer_set["gate"].gds_layer,
                size = 15
            )
            if config.add_pads and gate_pad is not None and drain_pad is not None:
                # align to upper right corner when pads are present
                text.move((drain_pad.x - text.x, gate_pad.y - text.y))
            else:
                # keep the label close to the active device when pads are omitted
                text.move((drain.xmax + 10 - text.xmin, gate.ymax + 10 - text.ymin))
            _ = TRANSISTOR << text
        else:
            text = pg.text(
                f"W/L\n{W_mesa}/{L_mesa-2*L_overlap}", layer=layer_set["gate"].gds_layer
            )
            if config.add_pads and drain_pad is not None:
                # align to drain / mesa when pads are present
                text.move((mesa.x - text.x, drain_pad.ymax - text.ymin + 10))
            else:
                text.move((mesa.x - text.x, mesa.ymax + 10 - text.ymin))
            _ = TRANSISTOR << text
        _ = TRANSISTOR << pg.union(text, layer=layer_set["sourcedrain"].gds_layer)

    return TRANSISTOR

def test_chip(cover_bottom: bool = True, ls: LayerSet = LayerSet()) -> Device:
    #### parameters to sweep ###
    TOP = Device("top")
    pad_size = (100, 100)

    # transistors
    L_gate = [1, 1.5, 2, 3, 5, 10, 20, 30, 50]
    L_overlap = [2, 5, 10]
    W_channel = [10, 20, 30, 50, 80, 100]

    # create transistors
    TRANSISTOR = pg.gridsweep(
        function=lambda L_ov, W, L_g: transistor(
            config=TransistorConfig(
                L_mesa=L_ov * 2 + L_g + 6,
                L_gate=L_g,
                L_overlap=L_ov,
                W_mesa=W,
                W_contact=W + 4,
                cover_bottom=cover_bottom,
                pad_size=pad_size,
                show_text=True,
            ),
            layer_set=ls,
        ),
        param_y={"L_g": L_gate * 2},
        param_x={"L_ov": L_overlap, "W": W_channel},
        spacing=(55, 30) if cover_bottom else (55, 31),
        separation=True,
        label_layer=cast(Any, None),
    )
    _ = TOP << TRANSISTOR

    TOP.move(-TOP.center)

    return TOP


if __name__ == "__main__":
    ls = default_layers()
    build_target = "single_transistor"
    add_locator = True

    if build_target == "single_transistor":
        output_device = transistor(
            config=TransistorConfig(
                add_pads=False,
                show_text=False,
            ),
            layer_set=ls,
        )
        if add_locator:
            output_device = add_locator_frame(
                output_device,
                layer=ls["gate"].gds_layer,
            )
        output_filename = "ITO-TFT-Single-Transistor-NoPads.gds"
    elif build_target == "test_chip":
        output_device = test_chip(False, ls)
        output_filename = "ITO-TFT-Transistor-Test.gds"
    else:
        raise ValueError(
            "build_target must be 'single_transistor' or 'test_chip'"
        )

    output_device.move(-output_device.center)
    output_device.write_gds(
        output_filename,
        unit=1e-6,
        precision=1e-9,
        auto_rename=True,
        max_cellname_length=28,
        cellname="top",
    )

    
