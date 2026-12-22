"""Frozen bytes of the default engine payload: an accidental change to the default table or model fails here."""

from __future__ import annotations

import hashlib
import json

from conftest import negative_material, positive_material

from os_optics_lc import Cell, DriveMap, Layer, __version__
from os_optics_lc.engine import to_modulator_model

#: SHA-256 of the canonical JSON below, with this package's version in each ``source`` replaced by ``<version>``.
#: Table values lie on the 1e-9 grid, which environments reproduce byte for byte (README *Table resolution*); change
#: this digest only together with a deliberate, documented change of the default payload.
GOLDEN_SHA256 = "99cd54bcd79b7146fc319da14a671de6e6d8fe7e282035802f66594b169e702d"


def _payload_digest() -> str:
    drive = DriveMap.linear(4, 0.0, 5.0)
    models = [
        to_modulator_model(Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=30.0,
                                mirror_reflectance=0.9, cover_layers=(Layer(1.52, 0.5),)),
                           drive, [532.0], pixel_count=(8, 4), pitch_mm=(0.008, 0.008), fill_factor=0.9,
                           validate=False),
        to_modulator_model(Cell(negative_material(), gap_um=3.0, mode="VA", pretilt_deg=88.0), drive, [633.0],
                           pixel_count=(8, 4), pitch_mm=(0.008, 0.008), fill_factor=0.9, validate=False),
    ]
    text = json.dumps(models, sort_keys=True, separators=(",", ":")).replace(f"os-optics-lc {__version__} ",
                                                                             "os-optics-lc <version> ")
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def test_default_payload_bytes_are_frozen():
    assert _payload_digest() == GOLDEN_SHA256
