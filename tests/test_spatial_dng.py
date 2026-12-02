from argparse import Namespace
from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest
import tifffile

from app.spatial.dng import perspective, projection, run


def test_panorama_projection_uses_forward_and_seam():
    panorama = np.repeat(np.arange(16, dtype=np.uint8)[None, :, None], 8, axis=0)
    panorama = np.repeat(panorama, 3, axis=2)
    forward, focal = perspective(panorama, 0, size=5)
    seam, _ = perspective(panorama, 180, size=5)
    assert focal == pytest.approx(2.5)
    assert forward[2, 1, 0] < forward[2, 3, 0]
    assert seam[2, 1, 0] > seam[2, 3, 0]
    assert projection({"XMP": '<rdf:Description GPano:ProjectionType="equirectangular"/>'}) == (
        "equirectangular"
    )


def test_batch_checks_duplicates_dimensions_and_invalid_files(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    tags = [(50706, "B", 4, (1, 1, 0, 0), False), (33422, "B", 4, (0, 1, 1, 2), False)]
    for name, width in [("a", 32), ("b", 36)]:
        mosaic = np.arange(16 * width, dtype=np.uint16).reshape(16, width)
        tifffile.imwrite(source / f"{name}.dng", mosaic, photometric=32803, extratags=tags)
    copyfile(source / "a.dng", source / "duplicate.dng")
    (source / "broken.dng").write_bytes(b"broken")
    before = (source / "a.dng").read_bytes()
    output = tmp_path / "output"
    result = run(Namespace(
        source=source, output=output, max_files=4, max_bytes=10000, max_pixels=10000,
        convert=2, width=32, verified_panorama=False,
    ))
    assert result["source_count"] == 4
    assert result["valid_count"] == 3
    assert result["unique_candidate_stations"] == 2
    assert result["inconsistent_dimensions"]
    assert not result["depth_ifd_found"]
    assert len(list(output.glob("*.png"))) == 2
    assert len(list(output.glob("*.tiff"))) == 2
    assert (source / "a.dng").read_bytes() == before
