"""Contracts for efficient, geometry-preserving case-package augmentation."""

import numpy as np

from data.augmentation import Augmentation3D, NoAugmentation
from data.datasets import _apply_series_transform


def test_patch_collection_skips_independent_geometric_transform(monkeypatch):
    transform = Augmentation3D(
        apply_prob=1.0,
        intensity_shift_range=0.0,
        intensity_scale_range=(1.0, 1.0),
        noise_std=0.0,
    )

    def fail_geometric(*args, **kwargs):
        raise AssertionError("patches must not be independently transformed")

    monkeypatch.setattr(transform, "_apply_geometric", fail_geometric)
    lung = np.ones((3, 4, 5, 6), dtype=np.float32)
    mediastinum = np.ones_like(lung)

    lung_out, mediastinum_out = _apply_series_transform(
        transform,
        lung,
        mediastinum,
        np.ones((3,), dtype=np.float32),
        patch_collection=True,
    )

    np.testing.assert_array_equal(lung_out, lung)
    np.testing.assert_array_equal(mediastinum_out, mediastinum)


def test_no_augmentation_patch_collection_preserves_arrays():
    lung = np.ones((2, 3, 4, 5), dtype=np.float32)
    mediastinum = np.zeros_like(lung)

    lung_out, mediastinum_out = NoAugmentation().apply_patch_collection(
        lung, mediastinum
    )

    np.testing.assert_array_equal(lung_out, lung)
    np.testing.assert_array_equal(mediastinum_out, mediastinum)
