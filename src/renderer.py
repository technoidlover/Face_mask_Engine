"""
renderer.py

Draws facial landmarks, mesh tessellation, and highlighted regions onto
an OpenCV frame.
"""

from __future__ import annotations

import numpy as np
import cv2

from src.regions import REGIONS, MESH_TOPOLOGY, MeshColors
from src.analyzer import FaceMetrics
from src.mesh_topology import (
    FACEMESH_TESSELLATION,
    FACEMESH_CONTOURS,
    FACEMESH_LEFT_EYE,
    FACEMESH_RIGHT_EYE,
    FACEMESH_LEFT_EYEBROW,
    FACEMESH_RIGHT_EYEBROW,
    FACEMESH_LIPS,
    FACEMESH_FACE_OVAL,
    FACEMESH_IRISES,
)


class FaceRenderer:
    """
    Renders facial landmark overlays onto a BGR frame using OpenCV.

    Methods
    -------
    draw_points          – Dot at every landmark.
    draw_mesh            – Raw tessellation from mediapipe connection pairs.
    draw_tessellation    – Styled base-mesh with face-skin colour.
    draw_contours        – Per-region polyline outlines (structured).
    draw_colored_mesh    – Full structured multi-region colored mesh.
    draw_region          – Single filled-polygon region (legacy/toggle path).
    draw_all_regions     – All legacy filled regions.
    draw_metrics         – Analysis panel overlay.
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

    # ------------------------------------------------------------------ #
    # Structured / colored-mesh methods                                    #
    # ------------------------------------------------------------------ #

    def draw_tessellation(
        self,
        frame: np.ndarray,
        landmarks: list[tuple[int, int]],
        connections: list[tuple[int, int]] | None = None,
        color: tuple[int, int, int] = MeshColors.FACE_SKIN,
        thickness: int = 1,
    ) -> None:
        """
        Draw the full triangular tessellation with face-skin colouring.

        Uses ``FACEMESH_TESSELLATION`` from ``mesh_topology.py`` by default.
        Pass an explicit ``connections`` list to override.
        """        
        edges = connections if connections is not None else FACEMESH_TESSELLATION
        n = len(landmarks)
        for s, e in edges:
            if s < n and e < n:
                cv2.line(frame, landmarks[s], landmarks[e], color, thickness)

    def draw_contours(
        self,
        frame: np.ndarray,
        landmarks: list[tuple[int, int]],
        topology: dict | None = None,
    ) -> None:
        """
        Draw per-region polyline contours from ``MESH_TOPOLOGY``.

        Each region is drawn as a closed polyline with its specified
        colour and thickness.  No fill is applied — contours only.

        Parameters
        ----------
        frame:
            BGR image to draw onto (modified in-place).
        landmarks:
            List of (x, y) pixel coordinates.
        topology:
            Mapping of region-name → (pairs, color, thickness).  Defaults
            to ``regions.MESH_TOPOLOGY`` when *None*.
        """
        topo = topology if topology is not None else MESH_TOPOLOGY
        n = len(landmarks)
        for _name, (pairs, color, thick) in topo.items():
            for s, e in pairs:
                if s < n and e < n:
                    cv2.line(frame, landmarks[s], landmarks[e], color, thick)

    def draw_colored_mesh(
        self,
        frame: np.ndarray,
        landmarks: list[tuple[int, int]],
        topology: dict | None = None,
    ) -> None:
        """
        Full structured colored-mesh: tessellation base + region contours.

        Layer order (back → front):
          1. Triangular tessellation  — thin face-skin lines
          2. Coloured region contours — from mesh_topology constants
        """
        n = len(landmarks)

        # 1. Base tessellation
        for s, e in FACEMESH_TESSELLATION:
            if s < n and e < n:
                cv2.line(frame, landmarks[s], landmarks[e], MeshColors.FACE_SKIN, 1)

        # 2. Region contours from mesh_topology (colour + thickness per region)
        _region_layers: list[tuple[list[tuple[int, int]], tuple[int, int, int], int]] = [
            (FACEMESH_FACE_OVAL,     MeshColors.CONTOUR,    2),
            (FACEMESH_LEFT_EYE,      MeshColors.EYE,        1),
            (FACEMESH_RIGHT_EYE,     MeshColors.EYE,        1),
            (FACEMESH_LEFT_EYEBROW,  MeshColors.EYEBROW,    1),
            (FACEMESH_RIGHT_EYEBROW, MeshColors.EYEBROW,    1),
            (FACEMESH_LIPS,          MeshColors.LIPS_OUTER, 2),
            (FACEMESH_IRISES,        MeshColors.IRIS,       2),
        ]
        for pairs, color, thick in _region_layers:
            for s, e in pairs:
                if s < n and e < n:
                    cv2.line(frame, landmarks[s], landmarks[e], color, thick)

    # ------------------------------------------------------------------ #
    # Legacy filled-region method                                          #
    # ------------------------------------------------------------------ #

    def draw_region(
        self,
        frame: np.ndarray,
        landmarks: list[tuple[int, int]],
        region_indices: list[int],
        color: tuple[int, int, int],
        thickness: int | None = None,
        alpha: float | None = None,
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
        thickness:
            Outline thickness; defaults to ``_REGION_THICKNESS``.
        alpha:
            Fill alpha 0–1; defaults to ``_REGION_ALPHA``.
        """
        _thick = thickness if thickness is not None else self._REGION_THICKNESS
        _alpha = alpha    if alpha    is not None else self._REGION_ALPHA

        n = len(landmarks)
        pts = [landmarks[i] for i in region_indices if i < n]
        if len(pts) < 2:
            return

        pts_array = np.array(pts, dtype=np.int32)

        # Semi-transparent fill
        overlay = frame.copy()
        cv2.fillPoly(overlay, [pts_array], color)
        cv2.addWeighted(overlay, _alpha, frame, 1.0 - _alpha, 0, frame)

        # Opaque outline
        cv2.polylines(
            frame,
            [pts_array],
            isClosed=True,
            color=color,
            thickness=_thick,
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

    def draw_metrics(
        self,
        frame: np.ndarray,
        metrics: FaceMetrics,
    ) -> None:
        """
        Draw a semi-transparent metrics panel on the right side of the frame.

        Parameters
        ----------
        frame:
            BGR image to draw onto (modified in-place).
        metrics:
            Populated :class:`~src.analyzer.FaceMetrics` dataclass.
        """
        panel_w   = 260
        line_h    = 22
        padding   = 10
        fh, fw    = frame.shape[:2]

        rows: list[tuple[str, str, tuple[int, int, int]]] = [
            ("FACE ANALYSIS",          "",                                (180, 180, 180)),
            ("Shape",                  metrics.face_shape,                (100, 220, 255)),
            ("Face ratio",             f"{metrics.face_aspect_ratio:.3f}",   (180, 255, 160)),
            ("Eye size",               metrics.eye_size,                  (100, 220, 255)),
            ("Eye ratio (EAR)",        f"{metrics.eye_aspect_ratio:.3f}",    (180, 255, 160)),
            ("Interocular ratio",      f"{metrics.interocular_ratio:.3f}",   (180, 255, 160)),
            ("Nose length ratio",      f"{metrics.nose_length_ratio:.3f}",   (180, 255, 160)),
            ("Nose width ratio",       f"{metrics.nose_width_ratio:.3f}",    (180, 255, 160)),
            ("Lip thickness ratio",    f"{metrics.lip_thickness_ratio:.3f}", (180, 255, 160)),
            ("Symmetry",               f"{metrics.symmetry_score:.1f} / 100",  self._score_color(metrics.symmetry_score)),
            ("Golden ratio",           f"{metrics.golden_ratio_score:.1f} / 100", self._score_color(metrics.golden_ratio_score)),
        ]

        panel_h = padding * 2 + len(rows) * line_h
        x0      = fw - panel_w - padding
        y0      = padding

        # Semi-transparent dark background
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0 - 6, y0 - 6), (fw - padding + 6, y0 + panel_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        for i, (label, value, color) in enumerate(rows):
            y = y0 + padding + i * line_h
            if i == 0:
                # Section header
                cv2.putText(frame, label, (x0, y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.52, (220, 220, 220), 1, cv2.LINE_AA)
                cv2.line(frame, (x0, y + 3), (fw - padding, y + 3), (60, 60, 60), 1)
            else:
                cv2.putText(frame, f"{label}:", (x0, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (160, 160, 160), 1, cv2.LINE_AA)
                cv2.putText(frame, value, (x0 + 145, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1, cv2.LINE_AA)

    @staticmethod
    def _score_color(score: float) -> tuple[int, int, int]:
        """Return a BGR colour that grades from red (0) → yellow (50) → green (100)."""
        t = max(0.0, min(1.0, score / 100.0))
        if t < 0.5:
            # red → yellow
            r, g, b = 60, int(t * 2 * 220), 255
        else:
            # yellow → green
            r, g, b = 60, 220, int((1 - t) * 2 * 255)
        return (b, g, r)  # BGR
