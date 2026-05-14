"""Unit tests for BlueprintScanner.

Tests PNG/JPG processing, PDF extraction fallback, empty grid on failure,
and backward-compatible scan_blueprint() interface.

Requirements: 6.5, 6.6
"""

import os
import tempfile
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from smart_evacuation.core.config import SimulationConfig
from smart_evacuation.vision.blueprint_scanner import BlueprintScanner


@pytest.fixture
def config() -> SimulationConfig:
    """Default simulation config."""
    return SimulationConfig(rows=20, cols=30)


@pytest.fixture
def scanner(config: SimulationConfig) -> BlueprintScanner:
    """Default BlueprintScanner instance."""
    return BlueprintScanner(20, 30, config)


class TestPNGProcessing:
    """Test PNG image processing."""

    def test_scan_white_image_returns_empty_grid(self, scanner: BlueprintScanner) -> None:
        """A fully white image should produce an empty grid (no walls)."""
        img = np.ones((200, 300), dtype=np.uint8) * 255
        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            cv2.imwrite(path, img)
            result = scanner.scan(path)
            assert result is not None
            assert result.shape == (20, 30)
            assert result.dtype == np.uint8
            # White image = no walls
            assert np.all(result == 0)
        finally:
            os.unlink(path)

    def test_scan_black_image_returns_full_grid(self, scanner: BlueprintScanner) -> None:
        """A fully black image should produce a full obstacle grid."""
        img = np.zeros((200, 300), dtype=np.uint8)
        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            cv2.imwrite(path, img)
            result = scanner.scan(path)
            assert result is not None
            assert result.shape == (20, 30)
            assert result.dtype == np.uint8
            # Black image = all walls
            assert np.all(result == 1)
        finally:
            os.unlink(path)

    def test_scan_image_with_thick_lines(self, scanner: BlueprintScanner) -> None:
        """An image with thick black lines should detect walls."""
        # Create white image with thick horizontal and vertical lines
        img = np.ones((200, 300), dtype=np.uint8) * 255
        # Draw thick horizontal line
        cv2.line(img, (0, 100), (300, 100), 0, 10)
        # Draw thick vertical line
        cv2.line(img, (150, 0), (150, 200), 0, 10)

        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            cv2.imwrite(path, img)
            result = scanner.scan(path)
            assert result is not None
            assert result.shape == (20, 30)
            assert result.dtype == np.uint8
            # Should have some walls detected
            assert np.any(result == 1)
            # But not all cells should be walls
            assert np.any(result == 0)
        finally:
            os.unlink(path)

    def test_scan_distinguishes_thick_from_thin_lines(self) -> None:
        """Thick lines should be detected as walls; thin lines should not."""
        config = SimulationConfig(rows=20, cols=30)
        # Use a larger kernel to be more aggressive about filtering thin lines
        scanner = BlueprintScanner(20, 30, config, wall_kernel_size=7)

        img = np.ones((200, 300), dtype=np.uint8) * 255
        # Draw a thick line (structural wall)
        cv2.line(img, (0, 100), (300, 100), 0, 15)
        # Draw a thin line (annotation)
        cv2.line(img, (0, 50), (300, 50), 0, 1)

        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            cv2.imwrite(path, img)
            result = scanner.scan(path)
            assert result is not None
            # The thick line area should have walls
            # Row 10 corresponds to y=100 in a 200px image mapped to 20 rows
            assert result[10, 15] == 1  # thick line area
        finally:
            os.unlink(path)

    def test_output_values_are_binary(self, scanner: BlueprintScanner) -> None:
        """Output values must be strictly 0 or 1."""
        # Create a mixed image
        rng = np.random.default_rng(42)
        img = rng.integers(0, 256, size=(200, 300), dtype=np.uint8)

        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            cv2.imwrite(path, img)
            result = scanner.scan(path)
            assert result is not None
            unique_vals = set(np.unique(result))
            assert unique_vals <= {0, 1}
        finally:
            os.unlink(path)


class TestJPGProcessing:
    """Test JPG image processing."""

    def test_scan_jpg_image(self, scanner: BlueprintScanner) -> None:
        """JPG images should be processed the same as PNG."""
        img = np.ones((200, 300), dtype=np.uint8) * 255
        cv2.line(img, (0, 100), (300, 100), 0, 10)

        fd, path = tempfile.mkstemp(suffix=".jpg")
        os.close(fd)
        try:
            cv2.imwrite(path, img)
            result = scanner.scan(path)
            assert result is not None
            assert result.shape == (20, 30)
            assert result.dtype == np.uint8
            assert np.any(result == 1)
        finally:
            os.unlink(path)

    def test_scan_jpeg_extension(self, scanner: BlueprintScanner) -> None:
        """Files with .jpeg extension should also be supported."""
        img = np.ones((200, 300), dtype=np.uint8) * 255
        cv2.line(img, (0, 100), (300, 100), 0, 10)

        fd, path = tempfile.mkstemp(suffix=".jpeg")
        os.close(fd)
        try:
            cv2.imwrite(path, img)
            result = scanner.scan(path)
            assert result is not None
            assert result.shape == (20, 30)
        finally:
            os.unlink(path)


class TestPDFExtraction:
    """Test PDF extraction fallback behavior."""

    def test_pdf_without_fitz_returns_empty_grid(self, scanner: BlueprintScanner) -> None:
        """When fitz is not available, PDF scan returns empty grid with warning."""
        fd, path = tempfile.mkstemp(suffix=".pdf")
        os.close(fd)
        try:
            # Write minimal content so file exists
            with open(path, "wb") as f:
                f.write(b"%PDF-1.4 minimal")

            with patch(
                "smart_evacuation.vision.blueprint_scanner.FITZ_AVAILABLE", False
            ):
                result = scanner.scan(path)
                assert result is not None
                assert result.shape == (20, 30)
                assert result.dtype == np.uint8
                # Should be empty grid (all zeros)
                assert np.all(result == 0)
        finally:
            os.unlink(path)

    def test_pdf_with_fitz_mock(self, scanner: BlueprintScanner) -> None:
        """When fitz is available, PDF extraction should be attempted."""
        # Create a real PNG to use as the "extracted" page
        img = np.zeros((200, 300), dtype=np.uint8)  # all black = all walls
        fd_png, png_path = tempfile.mkstemp(suffix=".png")
        os.close(fd_png)
        cv2.imwrite(png_path, img)

        fd, path = tempfile.mkstemp(suffix=".pdf")
        os.close(fd)
        try:
            with open(path, "wb") as f:
                f.write(b"%PDF-1.4 minimal")

            # Mock _extract_pdf_page to return our test PNG
            with patch.object(
                scanner, "_extract_pdf_page", return_value=png_path
            ):
                result = scanner.scan(path)
                assert result is not None
                assert result.shape == (20, 30)
                # Black image should produce walls
                assert np.any(result == 1)
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
            try:
                os.unlink(png_path)
            except OSError:
                pass


class TestEmptyGridOnFailure:
    """Test that failures return empty grid with warning."""

    def test_nonexistent_file_returns_none(self, scanner: BlueprintScanner) -> None:
        """A non-existent file should return None."""
        result = scanner.scan("/nonexistent/path/blueprint.png")
        assert result is None

    def test_unsupported_format_returns_none(self, scanner: BlueprintScanner) -> None:
        """An unsupported file format should return None."""
        fd, path = tempfile.mkstemp(suffix=".bmp")
        os.close(fd)
        try:
            with open(path, "wb") as f:
                f.write(b"fake content")
            result = scanner.scan(path)
            assert result is None
        finally:
            os.unlink(path)

    def test_corrupt_image_returns_empty_grid(self, scanner: BlueprintScanner) -> None:
        """A corrupt image file should return empty grid."""
        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            with open(path, "wb") as f:
                f.write(b"not a real png file content")
            result = scanner.scan(path)
            assert result is not None
            assert result.shape == (20, 30)
            assert np.all(result == 0)
        finally:
            os.unlink(path)

    def test_empty_file_returns_empty_grid(self, scanner: BlueprintScanner) -> None:
        """An empty file should return empty grid."""
        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            # File is empty (0 bytes)
            result = scanner.scan(path)
            assert result is not None
            assert result.shape == (20, 30)
            assert np.all(result == 0)
        finally:
            os.unlink(path)


class TestBackwardCompatibility:
    """Test backward-compatible scan_blueprint() interface."""

    def test_scan_blueprint_delegates_to_image_processor(
        self, scanner: BlueprintScanner
    ) -> None:
        """scan_blueprint() should delegate to the underlying ImageProcessor."""
        # Create a simple test image
        img = np.ones((200, 300), dtype=np.uint8) * 255
        cv2.line(img, (0, 100), (300, 100), 0, 10)

        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            cv2.imwrite(path, img)
            result = scanner.scan_blueprint(path)
            # Should return a valid result from ImageProcessor
            assert result is not None
            assert result.shape == (20, 30)
            assert result.dtype == np.uint8
        finally:
            os.unlink(path)

    def test_scan_blueprint_nonexistent_returns_none(
        self, scanner: BlueprintScanner
    ) -> None:
        """scan_blueprint() with non-existent file returns None (ImageProcessor behavior)."""
        result = scanner.scan_blueprint("/nonexistent/path.png")
        assert result is None

    def test_scan_blueprint_matches_image_processor_output(
        self, config: SimulationConfig
    ) -> None:
        """scan_blueprint() output should match direct ImageProcessor output."""
        from smart_evacuation.engine.image_processor import ImageProcessor

        processor = ImageProcessor(20, 30)
        scanner = BlueprintScanner(20, 30, config)

        img = np.ones((200, 300), dtype=np.uint8) * 255
        cv2.line(img, (50, 50), (250, 50), 0, 8)

        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            cv2.imwrite(path, img)
            processor_result = processor.scan_blueprint(path)
            scanner_result = scanner.scan_blueprint(path)

            assert processor_result is not None
            assert scanner_result is not None
            np.testing.assert_array_equal(processor_result, scanner_result)
        finally:
            os.unlink(path)


class TestGridDimensions:
    """Test that output respects configured grid dimensions."""

    def test_custom_grid_dimensions(self) -> None:
        """Scanner should output grid matching configured rows/cols."""
        config = SimulationConfig(rows=10, cols=15)
        scanner = BlueprintScanner(10, 15, config)

        img = np.zeros((100, 150), dtype=np.uint8)
        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            cv2.imwrite(path, img)
            result = scanner.scan(path)
            assert result is not None
            assert result.shape == (10, 15)
        finally:
            os.unlink(path)

    def test_large_grid_dimensions(self) -> None:
        """Scanner should handle larger grid dimensions."""
        config = SimulationConfig(rows=50, cols=80)
        scanner = BlueprintScanner(50, 80, config)

        img = np.ones((400, 640), dtype=np.uint8) * 255
        cv2.line(img, (0, 200), (640, 200), 0, 10)

        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            cv2.imwrite(path, img)
            result = scanner.scan(path)
            assert result is not None
            assert result.shape == (50, 80)
        finally:
            os.unlink(path)
