"""MPP sources repeat SPS/PPS(/VPS) before every IDR (config-interval=-1).

GStreamer is replaced by mocks: the pipelines only run on a Rockchip board.
"""
from unittest.mock import MagicMock

import pytest

from retail_core.native import GStreamerMPPNative
from retail_core.video_mpp import GStreamerMPP


@pytest.mark.parametrize("codec", ["h264", "h265"])
@pytest.mark.parametrize("cls", [GStreamerMPP, GStreamerMPPNative])
def test_parser_repeats_parameter_sets(monkeypatch, cls, codec):
    made = {}

    def make(factory, _name):
        return made.setdefault(factory, MagicMock())

    source = cls("rtsp://cam/1")
    source.codec = codec
    monkeypatch.setattr(source, "_import_gi", lambda: (MagicMock(), MagicMock()))
    monkeypatch.setattr(source, "_make", make)
    source.start()

    # The native source builds its parser once the camera announces the codec.
    signal, on_pad_added = made["rtspsrc"].connect.call_args.args
    assert signal == "pad-added"
    pad = MagicMock()
    pad.get_current_caps.return_value.get_structure.return_value.get_string.side_effect = {
        "media": "video", "encoding-name": codec.upper()}.get
    on_pad_added(None, pad)

    made[f"{codec}parse"].set_property.assert_called_once_with("config-interval", -1)
