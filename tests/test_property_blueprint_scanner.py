# Feature: smart-building-evacuation, Property 13: Blueprint scanner output is a valid obstacle matrix
"""Property-based test: BlueprintScanner output is a valid obstacle matrix.

**Validates: Requirements 6.4**

For any input image (PNG or JPG), the BlueprintScanner output is either None
(on failure) or a numpy array of shape (rows, cols) with dtype uint8 and all
values in {0, 1}.
"""

import os
import tempfile

import cv2
import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from smart_evacuation.core.config import SimulationConfig
from smart_evacuation.vision.blueprint_scanner import BlueprintScanner


@st.composite
def random_image_file(draw: st.DrawFn) -> str:
    """Generate a random binary image saved as a PNG file.

    Creates images with random dimensions and random pixel values,
    simulating various floor plan inputs.
    """
    width = draw(st.integers(min_value=10, max_value=200))
    height = draw(st.integers(min_value=10, max_value=200))

    # Generate random grayscale image (simulates various floor plans)
    img = draw(
        st.builds(
            np.ndarray.__new__,
            st.just(np.ndarray),
            st.just((height, width)),
            st.just(np.uint8),
        )
    )
    # Fill with random data
    rng = np.random.default_rng(draw(st.integers(min_value=0, max_value=2**32 - 1)))
    img = rng.integers(0, 256, size=(height, width), dtype=np.uint8)

    # Save as PNG to a temporary file
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    cv2.imwrite(path, img)
    return path


@st.composite
def grid_dimensions(draw: st.DrawFn) -> tuple[int, int]:
    """Generate valid grid dimensions for the scanner."""
    rows = draw(st.integers(min_value=5, max_value=50))
    cols = draw(st.integers(min_value=5, max_value=50))
    return rows, cols


@given(
    dims=grid_dimensions(),
    seed=st.integers(min_value=0, max_value=2**32 - 1),
    width=st.integers(min_value=10, max_value=200),
    height=st.integers(min_value=10, max_value=200),
)
@settings(max_examples=50, deadline=None)
def test_blueprint_scanner_output_validity(
    dims: tuple[int, int],
    seed: int,
    width: int,
    height: int,
) -> None:
    """Property 13: Blueprint scanner output is a valid obstacle matrix.

    For any input image, the BlueprintScanner output is either None (on failure)
    or a numpy array of shape (rows, cols) with dtype uint8 and all values in {0, 1}.

    **Validates: Requirements 6.4**
    """
    rows, cols = dims
    config = SimulationConfig(rows=rows, cols=cols)
    scanner = BlueprintScanner(rows, cols, config)

    # Generate a random image
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=(height, width), dtype=np.uint8)

    # Save as PNG
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        cv2.imwrite(path, img)

        result = scanner.scan(path)

        # Result must be either None or a valid obstacle matrix
        if result is not None:
            # Shape must match (rows, cols)
            assert result.shape == (rows, cols), (
                f"Expected shape ({rows}, {cols}), got {result.shape}"
            )
            # dtype must be uint8
            assert result.dtype == np.uint8, (
                f"Expected dtype uint8, got {result.dtype}"
            )
            # All values must be in {0, 1}
            unique_values = set(np.unique(result))
            assert unique_values <= {0, 1}, (
                f"Expected values in {{0, 1}}, got {unique_values}"
            )
    finally:
        os.unlink(path)
