"""STEP reading and B-Rep feature extraction for the pretrained BRepFormer.

The extraction is a port of `scripts/step_to_brep.py` from MM-CAD
(https://github.com/exanos/MMCAD, MIT License, Copyright (c) 2026 Anush
Bharathi, Ananthakrishnan A, Ramanathan Muthuganapathy) from pythonocc-core to
the OCP bindings. The numbers it computes are the same as the original: only
geometry and topology are read, never STEP metadata.

Face features (16 columns), in raw units:
    0-2   mean xyz of a 32x32 grid over the untrimmed UV box of the face
    3-5   std xyz of that grid
    6-8   min xyz
    9-11  max xyz
    12-14 unit normal from central differences at grid cell (16, 16)
    15    product of the two largest bounding box extents
"""

from pathlib import Path

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.collections import (
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher
    as EdgeFacesMap,
)
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Face, TopoDS_Shape


class BRepExtractor:
    """Reads STEP solids and extracts BRepFormer features."""

    MAX_FACES: int = 192  # faces kept by the pretrained model
    MAX_EDGES: int = 512  # edges kept by the pretrained model
    GRID_SIZE: int = 32  # points per side of the sampling grid of a face
    NORMAL_GRID: int = 10  # grid used to pick the point of the face normal
    INFINITE_PARAMETER: float = 1e10  # above this, a UV bound is infinite
    CLAMPED_PARAMETER: float = 100.0  # replacement for an infinite UV bound
    NORMAL_EPSILON: float = 1e-8  # below this norm, a normal is degenerate
    NORMAL_TOLERANCE: float = 1e-6  # tolerance of the OCC surface properties
    FEATURE_SIZE: int = 16  # values per face

    # arrays that hold xyz vectors, and rotate with the part
    VECTOR_KEYS: tuple[str, ...] = ("face_centroids", "face_normals")

    @staticmethod
    def read_step(path: Path) -> TopoDS_Shape:
        """Reads the solid of a STEP file.

        Args:
            path: STEP file to read.

        Returns:
            The shape of the file.

        Raises:
            ValueError: if the file cannot be read or holds no shape.
        """
        reader: STEPControl_Reader = STEPControl_Reader()
        if reader.ReadFile(str(path)) != IFSelect_RetDone:
            raise ValueError(f"cannot read STEP file: {path}")
        reader.TransferRoots()
        shape: TopoDS_Shape = reader.OneShape()
        if shape.IsNull():
            raise ValueError(f"STEP file holds no shape: {path}")
        return shape

    @classmethod
    def extract_brep_features(
        cls, shape: TopoDS_Shape
    ) -> dict[str, np.ndarray] | None:
        """Extracts the raw BRepFormer inputs of a shape.

        Args:
            shape: solid to describe, in the pose it must be described in.

        Returns:
            Raw (unnormalized) arrays: face_features (192, 16), face_centroids
            (192, 3), face_normals (192, 3), edge_to_faces (512, 2), face_mask
            (192,), num_faces and num_edges. None when the shape has no face.
        """
        face_grids, faces = cls._sample_face_grids(shape)
        if not face_grids:
            return None
        edges: list[TopoDS_Edge] = cls._list_edges(shape)
        num_faces: int = len(face_grids)
        num_edges: int = min(len(edges), cls.MAX_EDGES)

        face_mask: np.ndarray = np.zeros(cls.MAX_FACES, dtype=np.float32)
        face_mask[:num_faces] = 1.0
        face_features: np.ndarray = cls._face_features(face_grids)
        return {
            "face_features": face_features,
            "face_centroids": face_features[:, 0:3].copy(),
            "face_normals": cls._face_normals(faces),
            "edge_to_faces": cls._edge_to_faces(
                shape, edges[:num_edges], faces
            ),
            "face_mask": face_mask,
            "num_faces": np.array(num_faces, dtype=np.int32),
            "num_edges": np.array(num_edges, dtype=np.int32),
        }

    @classmethod
    def apply_signed_permutation(
        cls, features: dict[str, np.ndarray], matrix: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Rotates extracted features by a signed permutation matrix.

        A signed permutation (axis swaps and sign flips) moves the sampled grid
        points exactly, so the result equals a new extraction of the rotated
        shape, without running OCC again.

        Args:
            features: arrays from `extract_brep_features`.
            matrix: (3, 3) signed permutation matrix with determinant +1.

        Returns:
            A copy of the features in the rotated pose.
        """
        rotated: dict[str, np.ndarray] = dict(features)
        for key in cls.VECTOR_KEYS:
            rotated[key] = features[key] @ matrix.T

        old: np.ndarray = features["face_features"]
        new: np.ndarray = old.copy()
        flips: np.ndarray = matrix.sum(axis=1) < 0
        source: np.ndarray = np.abs(matrix).argmax(axis=1)
        old_min: np.ndarray = old[:, 6:9][:, source]
        old_max: np.ndarray = old[:, 9:12][:, source]

        new[:, 0:3] = old[:, 0:3] @ matrix.T
        new[:, 3:6] = old[:, 3:6][:, source]
        # a sign flip turns the max into the new min, and the min into the max
        new[:, 6:9] = np.where(flips, -old_max, old_min)
        new[:, 9:12] = np.where(flips, -old_min, old_max)
        new[:, 12:15] = old[:, 12:15] @ matrix.T
        rotated["face_features"] = new
        return rotated

    @classmethod
    def _uv_box(
        cls, surface: BRepAdaptor_Surface
    ) -> tuple[float, float, float, float]:
        """Returns the surface's untrimmed UV box with finite bounds."""
        bounds: list[float] = [
            surface.FirstUParameter(),
            surface.LastUParameter(),
            surface.FirstVParameter(),
            surface.LastVParameter(),
        ]
        signs: list[float] = [-1.0, 1.0, -1.0, 1.0]
        for i, value in enumerate(bounds):
            if abs(value) > cls.INFINITE_PARAMETER:
                bounds[i] = signs[i] * cls.CLAMPED_PARAMETER
        return bounds[0], bounds[1], bounds[2], bounds[3]

    @staticmethod
    def _grid_parameter(
        low: float, high: float, index: int, size: int
    ) -> float:
        """Returns the parameter of a grid index inside [low, high]."""
        return low + (high - low) * index / max(size - 1, 1)

    @classmethod
    def _sample_face_grids(
        cls, shape: TopoDS_Shape
    ) -> tuple[list[np.ndarray], list[TopoDS_Face]]:
        """Samples a grid of xyz points on up to MAX_FACES readable faces."""
        grids: list[np.ndarray] = []
        faces: list[TopoDS_Face] = []
        explorer: TopExp_Explorer = TopExp_Explorer(shape, TopAbs_FACE)
        while explorer.More() and len(faces) < cls.MAX_FACES:
            try:
                face: TopoDS_Face = TopoDS.Face(explorer.Current())
                surface: BRepAdaptor_Surface = BRepAdaptor_Surface(face)
                u0, u1, v0, v1 = cls._uv_box(surface)
                grid: np.ndarray = np.zeros(
                    (cls.GRID_SIZE, cls.GRID_SIZE, 3), dtype=np.float32
                )
                for i in range(cls.GRID_SIZE):
                    u: float = cls._grid_parameter(u0, u1, i, cls.GRID_SIZE)
                    for j in range(cls.GRID_SIZE):
                        v: float = cls._grid_parameter(
                            v0, v1, j, cls.GRID_SIZE
                        )
                        try:
                            point = surface.Value(u, v)
                            grid[i, j] = [point.X(), point.Y(), point.Z()]
                        except Exception:
                            # as in MM-CAD: a failed point stays at zero
                            pass
                grids.append(grid)
                faces.append(face)
            except Exception:
                # as in MM-CAD: a face that cannot be read is skipped
                pass
            explorer.Next()
        return grids, faces

    @staticmethod
    def _list_edges(shape: TopoDS_Shape) -> list[TopoDS_Edge]:
        """Lists edges in explorer order, without removing repeated ones."""
        edges: list[TopoDS_Edge] = []
        explorer: TopExp_Explorer = TopExp_Explorer(shape, TopAbs_EDGE)
        while explorer.More():
            edges.append(TopoDS.Edge(explorer.Current()))
            explorer.Next()
        return edges

    @classmethod
    def _edge_to_faces(
        cls,
        shape: TopoDS_Shape,
        edges: list[TopoDS_Edge],
        faces: list[TopoDS_Face],
    ) -> np.ndarray:
        """Finds the (up to two) kept faces that share each kept edge."""
        links: np.ndarray = np.full((cls.MAX_EDGES, 2), -1, dtype=np.int32)
        # faces of each edge of the shape
        edge_faces = EdgeFacesMap()
        TopExp.MapShapesAndAncestors_s(
            shape, TopAbs_EDGE, TopAbs_FACE, edge_faces
        )
        for edge_index, edge in enumerate(edges):
            map_index: int = edge_faces.FindIndex(edge)
            if map_index <= 0:
                continue
            side: int = 0
            for ancestor in edge_faces.FindFromIndex(map_index):
                if side == 2:
                    break
                for face_index, face in enumerate(faces):
                    if face.IsSame(ancestor):
                        links[edge_index, side] = face_index
                        side += 1
                        break
        return links

    @classmethod
    def _face_features(cls, grids: list[np.ndarray]) -> np.ndarray:
        """Computes the 16 values of each face from its grid of points."""
        features: np.ndarray = np.zeros(
            (cls.MAX_FACES, cls.FEATURE_SIZE), dtype=np.float32
        )
        mid: int = cls.GRID_SIZE // 2
        for f, grid in enumerate(grids):
            points: np.ndarray = grid.reshape(-1, 3)
            features[f, 0:3] = points.mean(0)
            features[f, 3:6] = points.std(0)
            features[f, 6:9] = points.min(0)
            features[f, 9:12] = points.max(0)
            du: np.ndarray = (
                grid[min(mid + 1, cls.GRID_SIZE - 1), mid]
                - grid[max(mid - 1, 0), mid]
            )
            dv: np.ndarray = (
                grid[mid, min(mid + 1, cls.GRID_SIZE - 1)]
                - grid[mid, max(mid - 1, 0)]
            )
            normal: np.ndarray = np.cross(du, dv)
            norm: float = float(np.linalg.norm(normal))
            if norm > cls.NORMAL_EPSILON:
                normal /= norm
            features[f, 12:15] = normal
            extents: np.ndarray = features[f, 9:12] - features[f, 6:9]
            features[f, 15] = np.prod(np.sort(np.abs(extents))[-2:])
        return features

    @classmethod
    def _face_normals(cls, faces: list[TopoDS_Face]) -> np.ndarray:
        """Computes each face's OCC surface normal for attention."""
        normals: np.ndarray = np.zeros((cls.MAX_FACES, 3), dtype=np.float32)
        k: int = cls.NORMAL_GRID // 2
        for f, face in enumerate(faces):
            try:
                surface: BRepAdaptor_Surface = BRepAdaptor_Surface(face)
                u0, u1, v0, v1 = cls._uv_box(surface)
                props: BRepLProp_SLProps = BRepLProp_SLProps(
                    surface,
                    cls._grid_parameter(u0, u1, k, cls.NORMAL_GRID),
                    cls._grid_parameter(v0, v1, k, cls.NORMAL_GRID),
                    1,
                    cls.NORMAL_TOLERANCE,
                )
                if props.IsNormalDefined():
                    direction = props.Normal()
                    normals[f] = [direction.X(), direction.Y(), direction.Z()]
            except Exception:
                # as in MM-CAD: a normal that cannot be computed stays at zero
                pass
        return normals
