"""Enhanced blueprint scanning with PDF support.

Wraps the existing ImageProcessor and adds:
- PDF first-page extraction (via PyMuPDF/fitz, optional dependency)
- Enhanced structural wall detection using morphological operations
- Configurable parameters for distinguishing thick walls from thin annotations
"""

import logging
import os
import tempfile
from typing import Any

import numpy as np

from smart_evacuation.core.config import SimulationConfig
from smart_evacuation.engine.image_processor import ImageProcessor

logger = logging.getLogger(__name__)

# Optional cv2 import
cv2: Any = None
try:
    import cv2

    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

# Optional fitz (PyMuPDF) import
fitz: Any = None
try:
    import fitz  # type: ignore[import-untyped]

    FITZ_AVAILABLE = True
except ImportError:
    FITZ_AVAILABLE = False


class BlueprintScanner:
    """Enhanced blueprint scanning with PDF support. Wraps existing ImageProcessor.

    Parameters
    ----------
    rows : int
        Grid height in cells.
    cols : int
        Grid width in cells.
    config : SimulationConfig
        Central simulation configuration.
    wall_kernel_size : int
        Morphological kernel size for structural wall detection.
        Larger values keep only thicker lines. Default: 5.
    threshold_value : int
        Binary threshold value for wall detection. Default: 127.
    """

    def __init__(
        self,
        rows: int,
        cols: int,
        config: SimulationConfig,
        *,
        wall_kernel_size: int = 5,
        threshold_value: int = 127,
    ):
        self._processor = ImageProcessor(rows, cols)
        self.config = config
        self.rows = rows
        self.cols = cols
        self.wall_kernel_size = wall_kernel_size
        self.threshold_value = threshold_value

    def scan(self, file_path: str) -> "np.ndarray | None":
        """Scan PNG, JPG, or PDF floor plan. Returns obstacle matrix or None.

        The output is a numpy array of shape (rows, cols) with dtype uint8
        and values in {0, 1} where 0=walkable and 1=obstacle.

        Parameters
        ----------
        file_path : str
            Path to the floor plan file (PNG, JPG, or PDF).

        Returns
        -------
        np.ndarray | None
            Binary obstacle grid, or None if the file cannot be processed.
        """
        if not os.path.isfile(file_path):
            logger.warning("File not found: %s", file_path)
            return None

        ext = os.path.splitext(file_path)[1].lower()

        if ext == ".pdf":
            return self._scan_pdf(file_path)
        elif ext in (".png", ".jpg", ".jpeg"):
            return self._scan_image(file_path)
        else:
            logger.warning("Unsupported file format: %s", ext)
            return None

    def scan_blueprint(self, image_path: str) -> "np.ndarray | None":
        """Backward-compatible interface — delegates to ImageProcessor.

        Parameters
        ----------
        image_path : str
            Path to the blueprint image.

        Returns
        -------
        np.ndarray | None
            Binary obstacle grid from the legacy ImageProcessor pipeline.
        """
        return self._processor.scan_blueprint(image_path)

    def _scan_pdf(self, pdf_path: str) -> "np.ndarray | None":
        """Process a PDF floor plan by extracting the first page as an image.

        Parameters
        ----------
        pdf_path : str
            Path to the PDF file.

        Returns
        -------
        np.ndarray | None
            Binary obstacle grid, or None if extraction fails.
        """
        temp_path = self._extract_pdf_page(pdf_path)
        if temp_path is None:
            logger.warning(
                "PDF extraction failed for %s; returning empty grid", pdf_path
            )
            return np.zeros((self.rows, self.cols), dtype=np.uint8)

        try:
            result = self._scan_image(temp_path)
            return result
        finally:
            # Clean up temporary file
            try:
                os.unlink(temp_path)
            except OSError:
                pass

    def _scan_image(self, image_path: str) -> "np.ndarray | None":
        """Process a PNG/JPG image using enhanced structural wall detection.

        Parameters
        ----------
        image_path : str
            Path to the image file.

        Returns
        -------
        np.ndarray | None
            Binary obstacle grid of shape (rows, cols) with dtype uint8.
        """
        if not CV2_AVAILABLE:
            logger.warning("OpenCV not available; cannot process image")
            return np.zeros((self.rows, self.cols), dtype=np.uint8)

        gray = self._load_grayscale(image_path)
        if gray is None:
            logger.warning(
                "Cannot load image: %s; returning empty grid", image_path
            )
            return np.zeros((self.rows, self.cols), dtype=np.uint8)

        try:
            wall_mask = self._detect_structural_walls(gray)
            # Resize to target grid dimensions
            resized = cv2.resize(
                wall_mask, (self.cols, self.rows), interpolation=cv2.INTER_NEAREST
            )
            # Ensure binary values {0, 1}
            result = (resized > 0).astype(np.uint8)
            return result
        except Exception as e:
            logger.warning(
                "Wall detection failed for %s: %s; returning empty grid",
                image_path,
                e,
            )
            return np.zeros((self.rows, self.cols), dtype=np.uint8)

    def _extract_pdf_page(self, pdf_path: str) -> "str | None":
        """Extract first page of PDF as temporary PNG. Returns temp path.

        Uses PyMuPDF (fitz) if available. If fitz is not installed,
        returns None with a warning.

        Parameters
        ----------
        pdf_path : str
            Path to the PDF file.

        Returns
        -------
        str | None
            Path to the temporary PNG file, or None if extraction fails.
        """
        if not FITZ_AVAILABLE:
            logger.warning(
                "PyMuPDF (fitz) not installed; PDF support unavailable. "
                "Install with: pip install PyMuPDF"
            )
            return None

        try:
            doc = fitz.open(pdf_path)
            if len(doc) == 0:
                logger.warning("PDF has no pages: %s", pdf_path)
                doc.close()
                return None

            page = doc[0]
            # Render at 2x resolution for better wall detection
            mat = fitz.Matrix(2.0, 2.0)
            pix = page.get_pixmap(matrix=mat)

            # Write to temporary file
            fd, temp_path = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            pix.save(temp_path)
            doc.close()
            return temp_path
        except Exception as e:
            logger.warning("PDF extraction error for %s: %s", pdf_path, e)
            return None

    def _detect_structural_walls(self, gray: np.ndarray) -> np.ndarray:
        """Enhanced wall detection distinguishing thick structural walls from annotations.

        Uses morphological opening with a larger kernel to keep only thick lines
        (structural walls) and remove thin lines (annotations, dimension text).

        Parameters
        ----------
        gray : np.ndarray
            Grayscale image as a 2D numpy array.

        Returns
        -------
        np.ndarray
            Binary mask where 255 = wall, 0 = free space.
        """
        # Step 1: Apply binary threshold (inverted so walls are white)
        _, binary = cv2.threshold(
            gray,
            self.threshold_value,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )

        # Step 2: Morphological opening with larger kernel to keep only thick lines
        # This removes thin annotation lines that don't survive the opening
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (self.wall_kernel_size, self.wall_kernel_size)
        )
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        # Step 3: Close small gaps in the remaining structural walls
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, close_kernel)

        return closed

    def _load_grayscale(self, image_path: str) -> "np.ndarray | None":
        """Load image as grayscale using cv2.

        Parameters
        ----------
        image_path : str
            Path to the image file.

        Returns
        -------
        np.ndarray | None
            Grayscale image array, or None if loading fails.
        """
        try:
            raw = np.fromfile(image_path, dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
            return img
        except Exception as e:
            logger.warning("Could not read image file %s: %s", image_path, e)
            return None
