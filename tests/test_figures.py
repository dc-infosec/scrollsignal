from hashlib import sha256

import numpy as np
import pytest
from evaluation import figures


def test_panel_displays_unrescaled_scores_and_preserves_missing_pixels(tmp_path):
    file = tmp_path / "panel-2.npz"
    values = np.full((200, 525), 0.2, dtype=np.float32)
    fields = {"v3_straight": values, "v3_curved": 1.0 - values, "target": values.copy()}
    fields["target"][0, 1] = np.nan
    np.savez(file, **fields)
    digest = sha256(file.read_bytes()).hexdigest()
    actual = figures.layers(file, digest, "v3")
    for obtained, original in zip(actual, fields.values(), strict=True):
        np.testing.assert_array_equal(obtained, original)
    with pytest.raises(ValueError, match="SHA256"):
        figures.layers(file, "f" * 64, "v3")
    fields["v3_curved"][0, 0] = 2.0
    np.savez(file, **fields)
    with pytest.raises(ValueError):
        figures.layers(file, sha256(file.read_bytes()).hexdigest(), "v3")


def test_comparison_order_includes_entire_frozen_study():
    assert set(figures.CASES) == {
        "w041",
        "w044",
        "2",
        "3",
        "4",
        "0",
        "w058",
        "w060",
        "extra-2",
        "extra-3",
        "extra-4",
    }
    assert len(figures.CASES) == 11
