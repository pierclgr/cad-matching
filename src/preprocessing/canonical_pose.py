"""Canonical pose of a solid, from its principal axes of inertia.

The base pose puts the area-weighted surface centre at the origin and the
principal axes on x, y, z: x is the longest direction, z the shortest. The
sign of each axis points to the side with more surface (third moment).

When two axes have a similar spread (variance), or a third moment is close
to zero, the pose is not unique. Candidates are signed permutations of the
base axes with determinant +1.
"""

from dataclasses import dataclass
from itertools import permutations, product
from typing import ClassVar

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.gp import gp_Trsf
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Shape


@dataclass(frozen=True)
class CanonicalPose:
    """Rigid transform that puts a solid in its canonical pose."""

    # relative gap below which the axis order is ambiguous
    VARIANCE_TIE_TOLERANCE: ClassVar[float] = 0.1
    # below this normalized third moment, the sign of an axis is unclear
    SKEW_TOLERANCE: ClassVar[float] = 0.1
    # relative linear deflection of the mesh used for the third moments
    MESH_LINEAR_DEFLECTION: ClassVar[float] = 0.01
    # angular deflection of that mesh, in radians
    MESH_ANGULAR_DEFLECTION: ClassVar[float] = 0.2

    rotation: np.ndarray  # (3, 3) base rotation, rows are the principal axes
    centre: np.ndarray  # (3,) area-weighted surface centre, in input units
    variances: np.ndarray  # (3,) surface variance along each axis, descending
    skewness: np.ndarray  # (3,) normalized third moment along each base axis
    candidates: np.ndarray  # (C, 3, 3) signed permutations, identity first

    @classmethod
    def from_shape(cls, shape: TopoDS_Shape) -> "CanonicalPose":
        """Computes the canonical pose of a solid.

        Args:
            shape: solid in any pose.

        Returns:
            The base pose and all the candidate poses.

        Raises:
            ValueError: if the solid has no surface area.
        """
        centre, axes, variances = cls._principal_axes(shape)
        triangles: np.ndarray = cls._surface_triangles(shape)
        skewness: np.ndarray = cls._skewness((triangles - centre) @ axes.T)

        # point each axis to the side with more surface
        signs: np.ndarray = np.where(skewness < 0, -1.0, 1.0)
        axes = axes * signs[:, None]
        skewness = skewness * signs
        if np.linalg.det(axes) < 0:
            # mirror frame: flip the axis with the least clear sign
            weakest: int = int(np.argmin(np.abs(skewness)))
            axes[weakest] = -axes[weakest]
            skewness[weakest] = -skewness[weakest]

        return cls(
            rotation=axes,
            centre=centre,
            variances=variances,
            skewness=skewness,
            candidates=cls._candidate_poses(variances, skewness),
        )

    def apply(self, shape: TopoDS_Shape) -> TopoDS_Shape:
        """Moves a solid into its base canonical pose.

        Args:
            shape: solid in its input pose.

        Returns:
            The solid with p' = rotation @ (p - centre).
        """
        translation: np.ndarray = -self.rotation @ self.centre
        trsf: gp_Trsf = gp_Trsf()
        trsf.SetValues(
            *self.rotation[0], translation[0],
            *self.rotation[1], translation[1],
            *self.rotation[2], translation[2],
        )
        return shape.Moved(TopLoc_Location(trsf))

    @staticmethod
    def _principal_axes(
        shape: TopoDS_Shape,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns the centre, principal axes (rows) and descending variances.

        OCC computes them exactly on the surfaces, so they do not depend on a
        mesh. Ties are judged on variances, not on moments of inertia: the two
        moments across a long part are both dominated by its length, so they
        are close even when its width and thickness differ a lot.
        """
        props: GProp_GProps = GProp_GProps()
        BRepGProp.SurfaceProperties_s(shape, props)
        if props.Mass() <= 0.0:
            raise ValueError(f"solid has no surface area: {props.Mass()}")

        centre_point = props.CentreOfMass()
        centre: np.ndarray = np.array(
            [centre_point.X(), centre_point.Y(), centre_point.Z()]
        )
        principal = props.PrincipalProperties()
        moments: np.ndarray = np.array(principal.Moments())
        axes: np.ndarray = np.array(
            [
                [axis.X(), axis.Y(), axis.Z()]
                for axis in (
                    principal.FirstAxisOfInertia(),
                    principal.SecondAxisOfInertia(),
                    principal.ThirdAxisOfInertia(),
                )
            ]
        )
        # moment about axis i = mass * (sum of variances - variance i)
        variances: np.ndarray = (moments.sum() / 2.0 - moments) / props.Mass()
        order: np.ndarray = np.argsort(-variances)
        return centre, axes[order], variances[order]

    @classmethod
    def _surface_triangles(cls, shape: TopoDS_Shape) -> np.ndarray:
        """Meshes the solid into triangles shaped (N, 3 corners, xyz)."""
        BRepMesh_IncrementalMesh(
            shape,
            cls.MESH_LINEAR_DEFLECTION,
            True,
            cls.MESH_ANGULAR_DEFLECTION,
            False,
        )
        triangles: list[np.ndarray] = []
        explorer: TopExp_Explorer = TopExp_Explorer(shape, TopAbs_FACE)
        while explorer.More():
            location: TopLoc_Location = TopLoc_Location()
            triangulation = BRep_Tool.Triangulation_s(
                TopoDS.Face(explorer.Current()), location
            )
            explorer.Next()
            if triangulation is None:
                continue
            trsf: gp_Trsf = location.Transformation()
            nodes: np.ndarray = np.array(
                [
                    triangulation.Node(i).Transformed(trsf).Coord()
                    for i in range(1, triangulation.NbNodes() + 1)
                ]
            )
            indices: np.ndarray = np.array(
                [
                    triangulation.Triangle(i).Get()
                    for i in range(1, triangulation.NbTriangles() + 1)
                ]
            ) - 1
            triangles.append(nodes[indices])
        return np.concatenate(triangles)

    @staticmethod
    def _skewness(triangles: np.ndarray) -> np.ndarray:
        """Normalized third moment of the surface along each axis.

        Uses the exact integrals of x^2 and x^3 over each flat triangle, so the
        result does not depend on how a flat face is split into triangles.

        Args:
            triangles: (N, 3 corners, 3 axes) corner coordinates, centred and
                expressed in the axes to measure.

        Returns:
            (3,) third moment divided by (second moment)^1.5, per axis.
        """
        edge_a: np.ndarray = triangles[:, 1] - triangles[:, 0]
        edge_b: np.ndarray = triangles[:, 2] - triangles[:, 0]
        areas: np.ndarray = 0.5 * np.linalg.norm(
            np.cross(edge_a, edge_b), axis=1
        )
        x1, x2, x3 = triangles[:, 0], triangles[:, 1], triangles[:, 2]
        # exact integrals over a triangle of x^2 and x^3, divided by its area
        mean_square: np.ndarray = (
            x1**2 + x2**2 + x3**2 + x1 * x2 + x1 * x3 + x2 * x3
        ) / 6.0
        mean_cube: np.ndarray = (
            x1**3 + x2**3 + x3**3
            + x1**2 * (x2 + x3) + x2**2 * (x1 + x3) + x3**2 * (x1 + x2)
            + x1 * x2 * x3
        ) / 10.0
        total: float = float(areas.sum())
        second: np.ndarray = (areas[:, None] * mean_square).sum(0) / total
        third: np.ndarray = (areas[:, None] * mean_cube).sum(0) / total
        return third / np.maximum(second, np.finfo(float).tiny) ** 1.5

    @classmethod
    def _candidate_poses(
        cls, variances: np.ndarray, skewness: np.ndarray
    ) -> np.ndarray:
        """Lists the plausible poses as signed permutations of the base axes.

        For each axis order allowed by tied variances, the signs are chosen as
        `from_shape` would choose them for that order. An axis with an
        unclear sign gives both signs. Only proper rotations (det +1) are
        kept.

        Args:
            variances: (3,) descending variances along the base axes.
            skewness: (3,) normalized third moments along the base axes.

        Returns:
            (C, 3, 3) signed permutation matrices, the identity first.
        """
        tied: list[bool] = [
            cls._is_tied(variances[1], variances[0]),
            cls._is_tied(variances[2], variances[1]),
        ]
        second_group: int = int(not tied[0])
        group: list[int] = [0, second_group, second_group + int(not tied[1])]
        sign_free: np.ndarray = np.abs(skewness) < cls.SKEW_TOLERANCE

        candidates: list[np.ndarray] = [np.eye(3)]
        for order in permutations(range(3)):
            # an axis may only move inside its group of tied variances
            if any(
                group[i] != group[source] for i, source in enumerate(order)
            ):
                continue
            sources: list[int] = list(order)
            clear_signs: list[float] = [
                -1.0 if skewness[source] < 0 else 1.0 for source in sources
            ]
            options: list[tuple[float, ...]] = [
                (1.0, -1.0) if sign_free[source] else (sign,)
                for source, sign in zip(sources, clear_signs)
            ]
            matrices = (
                cls._signed_permutation(sources, signs)
                for signs in product(*options)
            )
            proper: list[np.ndarray] = [
                matrix for matrix in matrices if np.linalg.det(matrix) > 0
            ]
            if not proper:
                # mirror frame: flip the axis with the least clear sign
                weakest: int = int(np.argmin(np.abs(skewness[sources])))
                clear_signs[weakest] = -clear_signs[weakest]
                proper = [cls._signed_permutation(sources, clear_signs)]
            candidates.extend(proper)
        # drop repeated matrices, keeping the first-seen order (identity first)
        stacked: np.ndarray = np.array(candidates)
        _, first_index = np.unique(stacked, axis=0, return_index=True)
        return stacked[np.sort(first_index)]

    @staticmethod
    def _signed_permutation(
        sources: list[int], signs: tuple[float, ...] | list[float]
    ) -> np.ndarray:
        """Builds a matrix whose row i is signs[i] times axis sources[i]."""
        matrix: np.ndarray = np.zeros((3, 3))
        matrix[range(3), sources] = signs
        return matrix

    @classmethod
    def _is_tied(cls, smaller: float, larger: float) -> bool:
        """True when two variances are within cls.VARIANCE_TIE_TOLERANCE."""
        return (larger - smaller) <= cls.VARIANCE_TIE_TOLERANCE * larger
