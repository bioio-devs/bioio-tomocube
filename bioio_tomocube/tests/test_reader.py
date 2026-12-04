#!/usr/bin/env python
# -*- coding: utf-8 -*-

import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pytest
from bioio_base import exceptions, test_utilities
from ome_types.model import OME

from bioio_tomocube import Reader

from .conftest import LOCAL_RESOURCES_DIR


@pytest.mark.parametrize(
    "filename, "
    "set_scene, "
    "expected_scenes, "
    "expected_shape, "
    "expected_dtype, "
    "expected_dims_order, "
    "expected_channel_names, "
    "expected_physical_pixel_sizes, "
    "expected_metadata_type",
    [
        pytest.param(
            "example.txt",
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            marks=pytest.mark.xfail(raises=exceptions.UnsupportedFileFormatError),
        ),
        (
            "251003.112316.6 Well Mito.018.Group1.A1.TP01.TCF",
            "3D",
            ("2DFLMIP/CH0", "2DFLMIP/CH1", "2DMIP", "3D", "3DFL/CH0", "3DFL/CH1"),
            (1, 70, 64, 64),
            np.float32,
            "TZYX",
            None,
            (0.874491274356842, 0.16256071627140045, 0.16256071627140045),
            OME,
        ),
        (
            "251003.112316.6 Well Mito.018.Group1.A1.TP01.TCF",
            "3DFL/CH1",
            ("2DFLMIP/CH0", "2DFLMIP/CH1", "2DMIP", "3D", "3DFL/CH0", "3DFL/CH1"),
            (1, 12, 64, 64),
            np.float32,
            "TZYX",
            None,
            (1.044531226158142, 0.1214757040143013, 0.1214757040143013),
            OME,
        ),
        (
            "251003.112316.6 Well Mito.018.Group1.A1.TP01.TCF",
            "2DMIP",
            ("2DFLMIP/CH0", "2DFLMIP/CH1", "2DMIP", "3D", "3DFL/CH0", "3DFL/CH1"),
            (1, 64, 64),
            np.float32,
            "TYX",
            None,
            (None, 0.16256071627140045, 0.16256071627140045),
            OME,
        ),
        (
            "251003.112316.6 Well Mito.018.Group1.A1.TP01.TCF",
            "2DFLMIP/CH1",
            ("2DFLMIP/CH0", "2DFLMIP/CH1", "2DMIP", "3D", "3DFL/CH0", "3DFL/CH1"),
            (1, 64, 64),
            np.float32,
            "TYX",
            None,
            (None, 0.1214757040143013, 0.1214757040143013),
            OME,
        ),
        (
            "251003.104445.6 Well Mito.003.Group1.A1.T001P01.TCF",
            "3D",
            ("2DFLMIP/CH0", "2DFLMIP/CH1", "2DMIP", "3D", "3DFL/CH0", "3DFL/CH1"),
            (3, 70, 64, 64),
            np.float32,
            "TZYX",
            None,
            (0.874491274356842, 0.16256071627140045, 0.16256071627140045),
            OME,
        ),
        (
            "251006.162843.myosin 24well plate.005.Group8.C5.T001P02.TCF",
            "3D",
            ("2DFLMIP/CH0", "2DMIP", "3D", "3DFL/CH0"),
            (4, 132, 64, 64),
            np.float32,
            "TZYX",
            None,
            (1.1059743165969849, 0.33200404047966003, 0.33200404047966003),
            OME,
        ),
        (
            "251006.162843.myosin 24well plate.005.Group8.C5.T001P02.TCF",
            "3DFL/CH0",
            ("2DFLMIP/CH0", "2DMIP", "3D", "3DFL/CH0"),
            (2, 27, 64, 64),
            np.float32,
            "TZYX",
            None,
            (1.044531226158142, 0.12126840651035309, 0.12126840651035309),
            OME,
        ),
    ],
)
def test_tomocube_reader(
    filename: str,
    set_scene: str,
    expected_scenes: Tuple[str, ...],
    expected_shape: Tuple[int, ...],
    expected_dtype: np.dtype,
    expected_dims_order: str,
    expected_channel_names: Optional[List[str]],
    expected_physical_pixel_sizes: Tuple[Optional[float], float, float],
    expected_metadata_type: type,
) -> None:
    # Construct full filepath
    uri = LOCAL_RESOURCES_DIR / filename

    # Run checks
    test_utilities.run_image_file_checks(
        ImageContainer=Reader,
        image=uri,
        set_scene=set_scene,
        expected_scenes=expected_scenes,
        expected_current_scene=set_scene,
        expected_shape=expected_shape,
        expected_dtype=expected_dtype,
        expected_dims_order=expected_dims_order,
        expected_channel_names=expected_channel_names,
        expected_physical_pixel_sizes=expected_physical_pixel_sizes,
        expected_metadata_type=expected_metadata_type,
    )


def test_multi_scene() -> None:
    uri = LOCAL_RESOURCES_DIR / "251003.112316.6 Well Mito.018.Group1.A1.TP01.TCF"
    test_utilities.run_multi_scene_image_read_checks(
        ImageContainer=Reader,
        image=uri,
        first_scene_id="3D",
        first_scene_shape=(1, 70, 64, 64),
        first_scene_dtype=np.dtype(np.float32),
        second_scene_id="3DFL/CH0",
        second_scene_shape=(1, 12, 64, 64),
        second_scene_dtype=np.dtype(np.float32),
        allow_same_scene_data=False,
        reader_kwargs={},
    )


@pytest.mark.parametrize("set_scene", ["3D", "3DFL/CH1", "2DFLMIP/CH0"])
def test_pixel_values_match_hdf5(set_scene: str) -> None:
    """Values are the stored integers cast to float32: HT is RI x 10 000."""
    uri = LOCAL_RESOURCES_DIR / "251003.112316.6 Well Mito.018.Group1.A1.TP01.TCF"
    rdr = Reader(uri)
    rdr.set_scene(set_scene)

    with h5py.File(uri, "r") as f:
        expected = f[f"Data/{set_scene}/000000"][()]
    np.testing.assert_array_equal(rdr.data[0], expected)

    if set_scene == "3D":
        assert 13_000 < rdr.data.min() < rdr.data.max() < 14_300


def test_ome_metadata() -> None:
    uri = LOCAL_RESOURCES_DIR / "251003.112316.6 Well Mito.018.Group1.A1.TP01.TCF"
    rdr = Reader(uri)
    ome = rdr.ome_metadata
    assert len(ome.images) == len(rdr.scenes) == 6
    objective = ome.instruments[0].objectives[0]
    assert objective.nominal_magnification == 40.0
    assert objective.lens_na == 0.68
    assert ome.experimenters[0].user_name == "Default"

    images = dict(zip(rdr.scenes, ome.images))
    assert images["3D"].acquisition_date == datetime(2025, 10, 3, 11, 23, 50, 702000)
    channel = images["3DFL/CH0"].pixels.channels[0]
    assert channel.name == "CH0"
    assert (channel.excitation_wavelength, channel.emission_wavelength) == (470, 525)
    assert images["3DFL/CH1"].pixels.channels[0].excitation_wavelength == 555


@pytest.mark.parametrize(
    "filename, set_scene, expected_size_t, expected_delta_t",
    [
        # Timelapse: every HT frame carries its offset from the first.
        (
            "251003.104445.6 Well Mito.003.Group1.A1.T001P01.TCF",
            "3D",
            3,
            [0.0, 82.771, 165.632],
        ),
        # FL acquired every third HT frame: the two stacks have their own T.
        (
            "251006.162843.myosin 24well plate.005.Group8.C5.T001P02.TCF",
            "3D",
            4,
            None,
        ),
        (
            "251006.162843.myosin 24well plate.005.Group8.C5.T001P02.TCF",
            "3DFL/CH0",
            2,
            None,
        ),
    ],
)
def test_ome_planes_carry_frame_times(
    filename: str,
    set_scene: str,
    expected_size_t: int,
    expected_delta_t: Optional[List[float]],
) -> None:
    uri = LOCAL_RESOURCES_DIR / filename
    rdr = Reader(uri)
    images = dict(zip(rdr.scenes, rdr.ome_metadata.images))
    pixels = images[set_scene].pixels

    assert pixels.size_t == expected_size_t
    if expected_delta_t is not None:
        assert [p.delta_t for p in pixels.planes] == expected_delta_t


@pytest.mark.parametrize(
    "filename, expected",
    [
        (
            "261117.112316.red NA068 lumenoid.001.Group8.C4.S001.TCF",
            {
                "3D": (1, None, None, None),
                "3DFL/CH0": (1, "FITC", 470, 525),
            },
        ),
        # DataCount in the FL modality group (25) matches neither channel.
        (
            "260611.170453.193 test.011.AICS-193 10k 3D.B5.T001P01.TCF",
            {
                "3D": (65, None, None, None),
                "3DFL/CH0": (17, "CH0", 470, 525),
                "3DFL/CH1": (33, "CH1", 640, 700),
            },
        ),
    ],
)
def test_ome_channels_and_frame_counts(
    filename: str,
    expected: Dict[str, Tuple[int, Optional[str], Optional[int], Optional[int]]],
) -> None:
    rdr = Reader(LOCAL_RESOURCES_DIR / filename)
    images = dict(zip(rdr.scenes, rdr.ome_metadata.images))

    for scene, (size_t, name, excitation, emission) in expected.items():
        pixels = images[scene].pixels
        assert pixels.size_t == len(pixels.planes) == size_t
        channel = pixels.channels[0]
        assert channel.name == name
        assert channel.excitation_wavelength == excitation
        assert channel.emission_wavelength == emission


def test_missing_recording_time_is_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    uri = tmp_path / "no_times.TCF"
    shutil.copy(
        LOCAL_RESOURCES_DIR / "251003.112316.6 Well Mito.018.Group1.A1.TP01.TCF", uri
    )
    with h5py.File(uri, "r+") as f:
        del f["Data/3D/000000"].attrs["RecordingTime"]

    with caplog.at_level(logging.INFO, logger="bioio_tomocube.metadata"):
        rdr = Reader(uri)
        images = dict(zip(rdr.scenes, rdr.ome_metadata.images))

    planes = images["3D"].pixels.planes
    assert planes[0].delta_t is None
    assert "no usable RecordingTime" in caplog.text
