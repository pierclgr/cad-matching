"""Pairwise face topology of a part, the attention-bias input of BRepFormer.

Computes the same values as MM-CAD `compute_topo_distances`, once per part
during preprocessing instead of at every forward pass. They do not change
with the candidate pose (hop counts, distance ratios, normal angles).

Channels of the (n, n, 3) block, for the n real faces:
    0  hop distance over the face-adjacency graph / (max finite + 1);
       unreachable pairs = 1
    1  centroid distance / bounding box diagonal of the centroids
    2  angle between face normals / pi
"""

import math

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import shortest_path


class FaceTopology:
    """Computes the pairwise face features used by BRepFormer."""

    DIAGONAL_EPSILON: float = 1e-8  # as MM-CAD: avoids a zero diagonal
    NORMAL_EPSILON: float = 1e-8  # as MM-CAD: minimum normal length

    @classmethod
    def compute(
        cls,
        edge_to_faces: np.ndarray,
        centroids: np.ndarray,
        normals: np.ndarray,
        num_faces: int,
    ) -> np.ndarray:
        """Computes the pairwise topology block of the real faces.

        Args:
            edge_to_faces: (E, 2) faces of each edge, -1 when missing.
            centroids: (F, 3) face centroids in the base pose.
            normals: (F, 3) face normals.
            num_faces: number of real faces n (padding rows are ignored).

        Returns:
            (n, n, 3) float32 block; n is at least 1, as in MM-CAD.
        """
        n: int = max(num_faces, 1)
        topology: np.ndarray = np.zeros((n, n, 3), dtype=np.float64)
        topology[:, :, 0] = cls._hop_channel(edge_to_faces, n)

        points: np.ndarray = centroids[:n].astype(np.float64)
        diagonal: float = float(
            np.linalg.norm(points.max(axis=0) - points.min(axis=0))
        )
        differences: np.ndarray = points[:, None, :] - points[None, :, :]
        topology[:, :, 1] = np.linalg.norm(differences, axis=-1) / (
            diagonal + cls.DIAGONAL_EPSILON
        )

        # float32 as in MM-CAD: arccos is very sensitive near 1, so float32
        # rounding gives the small non-zero self angles seen during training
        directions: np.ndarray = normals[:n].astype(np.float32)
        lengths: np.ndarray = np.linalg.norm(directions, axis=1, keepdims=True)
        directions = directions / np.maximum(
            lengths, np.float32(cls.NORMAL_EPSILON)
        )
        cosines: np.ndarray = np.clip(directions @ directions.T, -1.0, 1.0)
        topology[:, :, 2] = np.arccos(cosines) / np.float32(math.pi)
        return topology.astype(np.float32)

    @staticmethod
    def _hop_channel(edge_to_faces: np.ndarray, n: int) -> np.ndarray:
        """Normalized BFS hop distances between the n real faces."""
        links: np.ndarray = edge_to_faces.astype(np.int64)
        valid: np.ndarray = (
            (links >= 0).all(axis=1)
            & (links < n).all(axis=1)
            & (links[:, 0] != links[:, 1])
        )
        links = links[valid]
        # repeated edges add up, but unweighted hops ignore the values
        adjacency: csr_matrix = coo_matrix(
            (np.ones(len(links)), (links[:, 0], links[:, 1])), shape=(n, n)
        ).tocsr()
        hops: np.ndarray = shortest_path(
            adjacency, directed=False, unweighted=True
        )
        finite: np.ndarray = np.isfinite(hops)
        largest: float = float(hops[finite].max())
        hops[~finite] = largest + 1.0
        return hops / (largest + 1.0)
