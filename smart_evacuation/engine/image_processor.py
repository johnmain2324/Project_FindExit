"""
image_processor.py  –  Blueprint → 30×20 obstacle grid

Pipeline (OpenCV path):
    1. Load → Grayscale
    2. GaussianBlur(blur_ksize)     – blur thin strokes / JPEG noise before threshold
    3. Otsu threshold (BINARY_INV)  – walls = 255, background = 0
    4. MORPH_OPEN(open_kernel)      – removes isolated blobs < open_kernel px
                                      (dimension numbers, hatching, text)
    5. MORPH_CLOSE(close_kernel)    – closes small gaps inside real walls
    6. HoughLinesP                  – detect dominant straight wall segments
    7. Draw lines onto clean mask   – line_thickness px per segment
    8. Dilate mask(3×3)             – ensure lines cover full cell width
    9. Map mask → 30×20 grid        – cell marked if density ≥ cell_threshold
   10. clean_noise(matrix)          – remove isolated wall cells that have
                                      fewer than min_wall_neighbours neighbours

Fallback (no OpenCV):
    Pillow threshold + density check + clean_noise.
"""


from typing import Any
import numpy as np

cv2: Any = None
Image: Any = None

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


class ImageProcessor:
    """
    Converts a building blueprint image into a binary (rows × cols) obstacle
    matrix suitable for GraphManager.

    Parameters
    ----------
    rows, cols : int
        Grid dimensions.
    blur_ksize : int (odd)
        GaussianBlur kernel size.  Larger → more aggressive smoothing of thin
        strokes before thresholding.  Must be odd (e.g. 5, 7, 9).
    open_kernel : int
        MORPH_OPEN structuring-element size.  Removes connected components
        smaller than open_kernel × open_kernel pixels (dimension lines, text).
        Typical range: 3–7.
    close_kernel : int
        MORPH_CLOSE structuring-element size.  Closes small gaps in real walls.
    min_line_length : int
        HoughLinesP – minimum pixel length of a segment to keep.
    max_line_gap : int
        HoughLinesP – maximum gap allowed within one segment.
    hough_threshold : int
        HoughLinesP accumulator threshold.  Higher = fewer, stronger lines.
    line_thickness : int
        Thickness (px) when drawing Hough lines onto the wall mask.
    cell_threshold : float
        Fraction of wall pixels in a grid cell required to mark it obstacle.
    min_wall_neighbours : int
        clean_noise() threshold: a wall cell is removed if it has fewer than
        this many wall neighbours (4-connected).
        Default 1 → removes only completely isolated single cells.
        Set to 2 to also prune dead-end stubs (more aggressive).
    dark_threshold : int
        Fallback (no OpenCV): brightness below which a pixel is "dark".
    """

    def __init__(
        self,
        rows: int = 20,
        cols: int = 30,
        *,
        blur_ksize:          int   = 7,
        open_kernel:         int   = 3,
        close_kernel:        int   = 5,
        min_line_length:     int   = 35,
        max_line_gap:        int   = 10,
        hough_threshold:     int   = 55,
        line_thickness:      int   = 4,
        cell_threshold:      float = 0.10,
        min_wall_neighbours: int   = 1,
        dark_threshold:      int   = 128,
    ):
        self.rows                = rows
        self.cols                = cols
        # ensure blur kernel is odd
        self.blur_ksize          = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
        self.open_kernel         = open_kernel
        self.close_kernel        = close_kernel
        self.min_line_length     = min_line_length
        self.max_line_gap        = max_line_gap
        self.hough_threshold     = hough_threshold
        self.line_thickness      = line_thickness
        self.cell_threshold      = cell_threshold
        self.min_wall_neighbours = min_wall_neighbours
        self.dark_threshold      = dark_threshold

    # ──────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────

    def scan_blueprint(self, image_path: str) -> "np.ndarray | None":
        """
        Scan a blueprint image and return a (rows × cols) uint8 matrix.
        Values: 1 = obstacle/wall, 0 = free space.
        Returns None if the image cannot be loaded.
        """
        if not CV2_AVAILABLE:
            return self._scan_fallback(image_path)

        gray = self._load_grayscale(image_path)
        if gray is None:
            print(f"[ImageProcessor] Cannot load: {image_path}")
            return None

        img_h, img_w = gray.shape
        print(f"[ImageProcessor] Image size: {img_w}×{img_h}")

        # ── Step 1: GaussianBlur before threshold ──────────────────────
        # Blurring merges thin annotation strokes into the background so
        # Otsu's threshold ignores them.
        blurred = cv2.GaussianBlur(gray, (self.blur_ksize, self.blur_ksize), 0)

        # ── Step 2: Otsu threshold ─────────────────────────────────────
        _, binary = cv2.threshold(
            blurred, 0, 255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        # binary: walls = 255, background = 0

        # ── Step 3: MORPH_OPEN – remove small isolated blobs ──────────
        # Opening = erosion then dilation with the same kernel.
        # Any connected component smaller than open_kernel×open_kernel px
        # (dimension numbers, hatching dots, thin annotation lines) is erased.
        ok = cv2.getStructuringElement(
            cv2.MORPH_RECT, (self.open_kernel, self.open_kernel)
        )
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, ok)

        # ── Step 4: MORPH_CLOSE – seal gaps inside real walls ──────────
        ck = cv2.getStructuringElement(
            cv2.MORPH_RECT, (self.close_kernel, self.close_kernel)
        )
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, ck)

        # ── Step 5: HoughLinesP – detect dominant wall segments ────────
        edges = cv2.Canny(closed, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=self.hough_threshold,
            minLineLength=self.min_line_length,
            maxLineGap=self.max_line_gap,
        )

        # ── Step 6: Draw lines onto a clean wall mask ──────────────────
        wall_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        if lines is not None:
            print(f"[ImageProcessor] HoughLinesP found {len(lines)} segments")
            for seg in lines:
                x1, y1, x2, y2 = seg[0]
                cv2.line(wall_mask, (x1, y1), (x2, y2),
                         255, self.line_thickness)
        else:
            print("[ImageProcessor] No Hough lines – using morphology result")
            wall_mask = closed

        # ── Step 7: Dilate mask so lines cover full cell width ─────────
        spread = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        wall_mask = cv2.dilate(wall_mask, spread, iterations=1)

        # ── Step 8: Map pixel mask → grid matrix ───────────────────────
        matrix = self._mask_to_grid(wall_mask, img_h, img_w)
        before = int(matrix.sum())

        # ── Step 9: clean_noise – remove isolated wall cells ───────────
        matrix = self.clean_noise(matrix)
        after  = int(matrix.sum())

        print(f"[ImageProcessor] Obstacles: {before} raw → {after} after clean_noise")
        return matrix

    # ──────────────────────────────────────────────────────────────────
    # Noise cleaning
    # ──────────────────────────────────────────────────────────────────

    def clean_noise(self, matrix: "np.ndarray") -> "np.ndarray":
        """
        Remove isolated wall cells from the grid.

        A wall cell (value 1) is considered noise if it has fewer than
        `min_wall_neighbours` wall neighbours in the 4-connected sense
        (up / down / left / right).

        The pass is repeated until no more cells are removed, so that
        chains of isolated cells are fully pruned (e.g. a 2-cell stub
        where each cell only touches the other is removed in two passes).

        Parameters
        ----------
        matrix : np.ndarray, shape (rows, cols), dtype uint8
            Input obstacle matrix (1 = wall, 0 = free).

        Returns
        -------
        np.ndarray
            Cleaned matrix with the same shape and dtype.
        """
        result = matrix.copy()
        rows, cols = result.shape

        while True:
            removed = 0
            for r in range(rows):
                for c in range(cols):
                    if result[r, c] != 1:
                        continue
                    # Count 4-connected wall neighbours
                    neighbours = 0
                    if r > 0        and result[r - 1, c] == 1:
                        neighbours += 1
                    if r < rows - 1 and result[r + 1, c] == 1:
                        neighbours += 1
                    if c > 0        and result[r, c - 1] == 1:
                        neighbours += 1
                    if c < cols - 1 and result[r, c + 1] == 1:
                        neighbours += 1

                    if neighbours < self.min_wall_neighbours:
                        result[r, c] = 0
                        removed += 1

            if removed == 0:
                break   # stable – no more isolated cells

        return result

    # ──────────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────────

    def _mask_to_grid(self, mask: "np.ndarray",
                      img_h: int, img_w: int) -> "np.ndarray":
        """
        Divide mask into (rows × cols) cells.
        Mark a cell as obstacle if wall-pixel density ≥ cell_threshold.
        mask values: 255 = wall, 0 = free.
        """
        cell_h = img_h / self.rows
        cell_w = img_w / self.cols
        matrix = np.zeros((self.rows, self.cols), dtype=np.uint8)

        for r in range(self.rows):
            for c in range(self.cols):
                y0 = int(r * cell_h)
                y1 = max(y0 + 1, int((r + 1) * cell_h))
                x0 = int(c * cell_w)
                x1 = max(x0 + 1, int((c + 1) * cell_w))

                cell = mask[y0:y1, x0:x1]
                if cell.size == 0:
                    continue

                density = cell.mean() / 255.0
                if density >= self.cell_threshold:
                    matrix[r, c] = 1

        return matrix

    def _load_grayscale(self, image_path: str) -> "np.ndarray | None":
        """
        Load image as grayscale via cv2.imdecode + np.fromfile.
        This avoids cv2.imread's silent failure on non-ASCII paths (e.g.
        Vietnamese folder names on Windows).
        """
        try:
            raw = np.fromfile(image_path, dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
        except Exception as e:
            print(f"[ImageProcessor] Could not read file: {e}")
            return None

        if img is None:
            print(f"[ImageProcessor] cv2.imdecode returned None for: {image_path}")
        return img

    # ──────────────────────────────────────────────────────────────────
    # Fallback: no OpenCV
    # ──────────────────────────────────────────────────────────────────

    def _scan_fallback(self, image_path: str) -> "np.ndarray | None":
        """
        Pillow-based scan when OpenCV is not installed.
        Uses simple threshold + density check + clean_noise.
        """
        if not PIL_AVAILABLE:
            print(
                "[ImageProcessor] Neither opencv-python nor Pillow is installed.\n"
                "Run:  pip install opencv-python"
            )
            return None

        try:
            pil_img = Image.open(image_path).convert("L")
        except Exception as e:
            print(f"[ImageProcessor] Pillow error: {e}")
            return None

        gray         = np.array(pil_img)
        binary       = (gray < self.dark_threshold).astype(np.uint8) * 255
        img_h, img_w = binary.shape
        matrix       = self._mask_to_grid(binary, img_h, img_w)
        return self.clean_noise(matrix)
