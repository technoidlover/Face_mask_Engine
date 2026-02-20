"""
renderer.py

Draws facial landmarks, mesh tessellation, and highlighted regions onto
an OpenCV frame.
"""

from __future__ import annotations

import numpy as np
import cv2

from src.regions import REGIONS


class FaceRenderer:
    """
    Renders facial landmark overlays onto a BGR frame using OpenCV.

    Methods
    -------
    draw_points        – Draw every landmark as a small circle.
    draw_mesh          – Draw the full face-mesh tessellation as thin lines.
    draw_region        – Draw a single highlighted region by index list.
    draw_all_regions   – Draw all predefined regions from ``regions.py``.
    """

    # ------------------------------------------------------------------ #
    # Tuneable defaults                                                    #
    # ------------------------------------------------------------------ #

    _POINT_COLOR:  tuple[int, int, int] = (0, 255, 0)
    _POINT_RADIUS: int = 1
    _POINT_THICKNESS: int = -1  # filled

    _MESH_COLOR:     tuple[int, int, int] = (80, 80, 80)
    _MESH_THICKNESS: int = 1

    _REGION_ALPHA:     float = 0.35   # fill transparency
    _REGION_THICKNESS: int   = 2      # outline thickness

    # ------------------------------------------------------------------ #

    def draw_points(
        self,
        frame: np.ndarray,
        landmarks: list[tuple[int, int]],
    ) -> None:
        """
        Draw a small filled circle at every landmark position.

        Parameters
        ----------
        frame:
            BGR image to draw onto (modified in-place).
        landmarks:
            List of (x, y) pixel coordinates.
        """
        for x, y in landmarks:
            cv2.circle(
                frame,
                (x, y),
                self._POINT_RADIUS,
                self._POINT_COLOR,
                self._POINT_THICKNESS,
            )

    def draw_mesh(
        self,
        frame: np.ndarray,
        landmarks: list[tuple[int, int]],
        connections: object,
    ) -> None:
        """
        Draw the full face-mesh tessellation.

        Parameters
        ----------
        frame:
            BGR image to draw onto (modified in-place).
        landmarks:
            List of (x, y) pixel coordinates.
        connections:
            MediaPipe ``FACEMESH_TESSELATION`` frozenset of index pairs.
        """
        n = len(landmarks)
        for start_idx, end_idx in connections:
            if start_idx >= n or end_idx >= n:
                continue
            cv2.line(
                frame,
                landmarks[start_idx],
                landmarks[end_idx],
                self._MESH_COLOR,
                self._MESH_THICKNESS,
            )

    def draw_region(
        self,
        frame: np.ndarray,
        landmarks: list[tuple[int, int]],
        region_indices: list[int],
        color: tuple[int, int, int],
    ) -> None:
        """
        Draw a single region as a semi-transparent filled polygon with an outline.

        Parameters
        ----------
        frame:
            BGR image to draw onto (modified in-place).
        landmarks:
            List of (x, y) pixel coordinates.
        region_indices:
            Landmark indices that form the region boundary.
        color:
            BGR colour tuple.
        """
        n = len(landmarks)
        pts = [
            landmarks[i]
            for i in region_indices
            if i < n
        ]
        if len(pts) < 2:
            return

        pts_array = np.array(pts, dtype=np.int32)

        # Semi-transparent fill
        overlay = frame.copy()
        cv2.fillPoly(overlay, [pts_array], color)
        cv2.addWeighted(overlay, self._REGION_ALPHA, frame, 1 - self._REGION_ALPHA, 0, frame)

        # Opaque outline
        cv2.polylines(
            frame,
            [pts_array],
            isClosed=True,
            color=color,
            thickness=self._REGION_THICKNESS,
        )

    def draw_all_regions(
        self,
        frame: np.ndarray,
        landmarks: list[tuple[int, int]],
    ) -> None:
        """
        Draw every region defined in ``regions.REGIONS``.

        Parameters
        ----------
        frame:
            BGR image to draw onto (modified in-place).
        landmarks:
            List of (x, y) pixel coordinates.
        """
        for _name, (indices, color) in REGIONS.items():
            self.draw_region(frame, landmarks, indices, color)
