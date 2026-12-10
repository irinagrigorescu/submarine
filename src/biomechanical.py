########################################################################
###### IRINA GRIGORESCU
######
###### This file contains the implementation of the shear loss
########################################################################

import torch


def triangles_to_2d(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Convert 3D triangles into intrinsic 2D representations.

    Parameters
    ----------
    vertices : torch.Tensor
        Either:
            (V, 3)       unbatched vertices
            (B, V, 3)    batched vertices

    faces : torch.Tensor
        Either:
            (F, 3)       shared faces
            (B, F, 3)    batched faces

        If vertices are batched and faces have shape (F, 3),
        the same faces are used for every batch element.

    eps : float
        Numerical stability constant.

    Returns
    -------
    D : torch.Tensor
        Either:
            (F, 2, 2)       for unbatched input
            (B, F, 2, 2)    for batched input
    """

    if vertices.ndim not in (2, 3):
        raise ValueError(
            "vertices must have shape (V, 3) or (B, V, 3), "
            f"but received {tuple(vertices.shape)}"
        )

    if faces.ndim not in (2, 3):
        raise ValueError(
            "faces must have shape (F, 3) or (B, F, 3), "
            f"but received {tuple(faces.shape)}"
        )

    if vertices.shape[-1] != 3:
        raise ValueError(
            f"vertices must have final dimension 3, "
            f"but received {tuple(vertices.shape)}"
        )

    if faces.shape[-1] != 3:
        raise ValueError(
            f"faces must have final dimension 3, "
            f"but received {tuple(faces.shape)}"
        )

    # Remember whether the original vertices were unbatched.
    unbatched = vertices.ndim == 2

    if unbatched:
        vertices = vertices.unsqueeze(0)  # (1, V, 3)

    batch_size = vertices.shape[0]

    # Move faces to the correct device and ensure integer indexing.
    faces = faces.to(
        device=vertices.device,
        dtype=torch.long,
    )

    if faces.ndim == 2:
        # Shared connectivity across all batch elements.
        faces = faces.unsqueeze(0).expand(
            batch_size, -1, -1
        )

    elif faces.shape[0] == 1 and batch_size > 1:
        # A single batched face array can also be shared.
        faces = faces.expand(batch_size, -1, -1)

    elif faces.shape[0] != batch_size:
        raise ValueError(
            "The batch dimension of faces must be either 1 or "
            f"equal to the vertex batch size. Received vertices "
            f"batch size {batch_size} and faces batch size "
            f"{faces.shape[0]}."
        )

    # ---------------------------------------------------------
    # Gather triangle vertices
    #
    # triangles shape: (B, F, 3 vertices, 3 coordinates)
    # ---------------------------------------------------------

    batch_indices = torch.arange(
        batch_size,
        device=vertices.device,
    )[:, None, None]

    triangles = vertices[batch_indices, faces]

    v0 = triangles[:, :, 0, :]  # (B, F, 3)
    v1 = triangles[:, :, 1, :]
    v2 = triangles[:, :, 2, :]

    # Triangle edges originating from v0.
    E1 = v1 - v0               # (B, F, 3)
    E2 = v2 - v0               # (B, F, 3)

    # ---------------------------------------------------------
    # Intrinsic 2D coordinates
    #
    # E1_2D = [|E1|, 0]
    #
    # E2_2D = [x2, y2]
    # ---------------------------------------------------------

    len_E1 = torch.linalg.vector_norm(
        E1,
        dim=-1,
    ).clamp_min(eps)            # (B, F)

    # Projection of E2 onto E1.
    x2 = torch.sum(
        E1 * E2,
        dim=-1,
    ) / len_E1                  # (B, F)

    len_E2_sq = torch.sum(
        E2 * E2,
        dim=-1,
    )                           # (B, F)

    # Perpendicular height of E2.
    y2_sq = len_E2_sq - x2.square()

    y2 = torch.sqrt(
        y2_sq.clamp_min(eps)
    )                           # (B, F)

    zeros = torch.zeros_like(len_E1)

    # Rows of the 2x2 triangle matrix.
    first_row = torch.stack(
        [len_E1, x2],
        dim=-1,
    )                           # (B, F, 2)

    second_row = torch.stack(
        [zeros, y2],
        dim=-1,
    )                           # (B, F, 2)

    D = torch.stack(
        [first_row, second_row],
        dim=-2,
    )                           # (B, F, 2, 2)

    if unbatched:
        D = D.squeeze(0)        # (F, 2, 2)

    return D


def shear_loss_per_face(
    vertices_wm: torch.Tensor,
    vertices_sp: torch.Tensor,
    faces: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Calculate the scale-invariant shear/distortion loss per face.

    Parameters
    ----------
    vertices_wm : torch.Tensor
        Shape (V, 3) or (B, V, 3).

    vertices_sp : torch.Tensor
        Shape (V, 3) or (B, V, 3).

    faces : torch.Tensor
        Shape (F, 3) or (B, F, 3).

    Returns
    -------
    per_face_loss : torch.Tensor
        Shape:
            (F,)       for unbatched input
            (B, F)     for batched input
    """

    if vertices_wm.shape != vertices_sp.shape:
        raise ValueError(
            "WM and SP vertices must have identical shapes. "
            f"Received {tuple(vertices_wm.shape)} and "
            f"{tuple(vertices_sp.shape)}."
        )

    D_wm = triangles_to_2d(
        vertices_wm,
        faces,
        eps=eps,
    )

    D_sp = triangles_to_2d(
        vertices_sp,
        faces,
        eps=eps,
    )

    # ---------------------------------------------------------
    # Surface deformation gradient
    #
    # F = D_sp @ inverse(D_wm)
    #
    # solve is more numerically stable than explicitly
    # calculating the inverse.
    # ---------------------------------------------------------

    F = torch.linalg.solve(
        D_wm.transpose(-1, -2),
        D_sp.transpose(-1, -2),
    ).transpose(-1, -2)

    # Right Cauchy-Green tensor:
    #
    # C = F^T F
    #
    C = F.transpose(-1, -2) @ F

    # Surface Jacobian:
    #
    # J = sqrt(det(C))
    #
    det_C = torch.linalg.det(C).clamp_min(eps)
    J = torch.sqrt(det_C)

    # Remove isotropic area scaling:
    #
    # C_bar = C / J
    #
    C_bar = C / J[..., None, None]

    # Shape (2, 2), automatically broadcast over batch and faces.
    identity = torch.eye(
        2,
        dtype=C.dtype,
        device=C.device,
    )

    # Squared Frobenius distance from the identity.
    per_face_loss = torch.sum(
        (C_bar - identity).square(),
        dim=(-2, -1),
    )

    return per_face_loss


def shear_loss(
    vertices_wm: torch.Tensor,
    vertices_sp: torch.Tensor,
    faces: torch.Tensor,
    eps: float = 1e-8,
    reduction: str = "mean",
) -> torch.Tensor:
    """
    Calculate the shear/distortion loss.

    Parameters
    ----------
    reduction : {"mean", "sum", "none", "batchmean"}
        "mean":
            Mean over all batches and faces. Returns a scalar.

        "sum":
            Sum over all batches and faces. Returns a scalar.

        "none":
            Return the per-face values, shape (F,) or (B, F).

        "batchmean":
            Average over faces independently for each batch
            element. Returns shape (B,) for batched data.
    """

    per_face_loss = shear_loss_per_face(
        vertices_wm,
        vertices_sp,
        faces,
        eps=eps,
    )

    if reduction == "none":
        return per_face_loss

    if reduction == "mean":
        return per_face_loss.mean()

    if reduction == "sum":
        return per_face_loss.sum()

    if reduction == "batchmean":
        if per_face_loss.ndim == 1:
            return per_face_loss.mean().unsqueeze(0)

        return per_face_loss.mean(dim=-1)

    raise ValueError(
        "reduction must be one of "
        "{'mean', 'sum', 'none', 'batchmean'}, "
        f"but received {reduction!r}"
    )


def face_loss_to_vertex_loss(
    per_face_loss,
    faces,
    n_vertices,
):
    """
    Convert per-face loss to per-vertex loss by averaging the losses
    of all faces incident to each vertex.

    Parameters
    ----------
    per_face_loss : torch.Tensor
        Shape (F,)

    faces : torch.LongTensor
        Shape (F, 3)

    n_vertices : int
        Number of vertices in the mesh.

    Returns
    -------
    per_vertex_loss : torch.Tensor
        Shape (V,)
    """

    device = per_face_loss.device
    dtype = per_face_loss.dtype

    # Accumulated loss for each vertex
    vertex_loss = torch.zeros(
        n_vertices,
        dtype=dtype,
        device=device,
    )

    # Number of faces contributing to each vertex
    vertex_count = torch.zeros(
        n_vertices,
        dtype=dtype,
        device=device,
    )

    # Each face contributes its loss to all 3 of its vertices
    for i in range(3):
        vertex_indices = faces[:, i]

        vertex_loss.scatter_add_(
            0,
            vertex_indices,
            per_face_loss,
        )

        vertex_count.scatter_add_(
            0,
            vertex_indices,
            torch.ones_like(per_face_loss),
        )

    # Mean over incident faces
    per_vertex_loss = vertex_loss / vertex_count.clamp_min(1)

    return per_vertex_loss
