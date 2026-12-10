########################################################################
###### IRINA GRIGORESCU
######
###### This contains code to calculate metrics on meshes
########################################################################

import numpy as np
from scipy.spatial import cKDTree
import torch
from src.inflate import mris_inflate
from src.mesh import adjacency_matrix
from src.util import apply_affine


########################################################
#### SURFACE METRICS
########################################################
def calculate_average_thickness(vert_inner_surface, vert_outer_surface, return_surface=False):
    """
    Calculate average thickness between inner surface (WM) to the outer surface (pial)

    :param vert_inner_surface: vertices of the inner surface such as white matter surface (|V|,)
    :param vert_outer_surface: vertices of the outer surface such as pial surface (|V|,)
    :param return_surface: True/False if to return cortical thickness, (|V|) numpy.array

    :return: d_mean, d_std, d_median, d_min, d_max, d_in2out, d_out2in, [thickness (|V|,)] (optional)
    """
    tree_outer = cKDTree(vert_outer_surface, leafsize=20)
    tree_inner = cKDTree(vert_inner_surface, leafsize=20)

    dist_inner2outer, _ = tree_outer.query(vert_inner_surface, k=1)
    dist_outer2inner, _ = tree_inner.query(vert_outer_surface, k=1)

    dist_all = np.concatenate([dist_inner2outer, dist_outer2inner])

    d_mean = float(np.mean(dist_all))
    d_std  = float(np.std(dist_all))
    d_median = float(np.median(dist_all))
    d_min = float(np.min(dist_all))
    d_max = float(np.max(dist_all))
    d_in2out = float(np.mean(dist_inner2outer))
    d_out2in = float(np.mean(dist_outer2inner))

    if return_surface:
        thickness = 0
        thickness += dist_outer2inner / 2.0
        thickness += dist_inner2outer / 2.0

        return d_mean, d_std, d_median, d_min, d_max, d_in2out, d_out2in, thickness

    else:
        return d_mean, d_std, d_median, d_min, d_max, d_in2out, d_out2in

###################################################
################################################### Please check individual repositories for original code below
###################################################
def metric_dilation(metric, face, roi=None, n_iters=10):
    """
    Metric dilation within the region of interest.
    For original code please see: https://github.com/m-qiang/dhcp-dl-neonatal

    :param metric: surface metric, (1,|V|,1) torch.Tensor
    :param face: mesh faces, (1,|V|,3) torch.LongTensor
    :param roi: region of interest, (|V|) numpy.array
    :param n_iters: number of dilation iterations, int

    :return: metric: dilated surface metric, (1,|V|,1) torch.Tensor
    """

    # compute adjacency matrix
    A = adjacency_matrix(face)
    for n in range(n_iters):
        # find all nonzero metric values
        metric_nonzero = 1. - (metric == 0).float()
        # weighted without the zero metric
        degree = A.bmm(metric_nonzero) + 1e-8
        # only update the metrics with zero values
        metric += (1. - metric_nonzero) * A.bmm(metric) / degree
    metric = metric[0, :, 0].cpu().numpy()
    if roi is not None:
        metric = metric * roi
    return metric


def sulcal_depth(vert, face, nsteps=10, return_vertices=False, verbose=False):
    """
    Estimate sulcal depth by inflating the surface.
    For original code please see: https://github.com/m-qiang/dhcp-dl-neonatal

    :param vert: mesh vertices, (1,|V|,3) torch.Tensor
    :param face: mesh faces, (1,|F|,3) torch.LongTensor
    :param nsteps: number of steps to estimate sulcal depth
    :param return_vertices: whether to return vertices as well as sulcal depth map
    :param verbose: if report

    :return: inflatedvert: inflated vertices, (1,|V|,3) torch.Tensor
             sulc: sulcal depth, (|V|) numpy.array
    """

    inflatedvert, sulc = mris_inflate(
        vert, face, n_steps=nsteps, track_sulcal_depth=True, verbose=verbose)

    ## remember that inflated vert are pytorch,
    ## so you need to do inflatedvert[0].cpu().numpy()
    if return_vertices:
        return inflatedvert, sulc
    else:
        return sulc


########################################################
#### SURFACE SHAPE AND AREA METRICS -- FOR SHEAR MODEL
########################################################
from src.biomechanical import shear_loss

@torch.no_grad()
def calculate_shear_metrics(
    vert_wm,
    vert_sp,
    faces,
    device="cpu",
    area_eps=1e-12,
    shape_eps=1e-12,
):
    """Compute scalar surface shear loss and stretch anisotropy summaries.

    Accepts unbatched (V, 3) or batched (1, V, 3) NumPy arrays or PyTorch tensors
    and returns a dictionary of Python floats.
    """
    if area_eps < 0 or shape_eps < 0:
        raise ValueError("Tolerances must be nonnegative.")

    # Normalize inputs to unbatched tensors on the target device
    wm_raw = torch.as_tensor(vert_wm, device=device)
    sp_raw = torch.as_tensor(vert_sp, device=device)
    f = torch.as_tensor(faces, device=device)

    if wm_raw.ndim == 3:
        wm_raw = wm_raw.squeeze(0)
    if sp_raw.ndim == 3:
        sp_raw = sp_raw.squeeze(0)
    if f.ndim == 3:
        f = f.squeeze(0)

    if wm_raw.ndim != 2 or wm_raw.shape[-1] != 3 or wm_raw.shape != sp_raw.shape:
        raise ValueError("WM and SP vertices must have identical (V, 3) shapes.")
    if f.ndim != 2 or f.shape[-1] != 3 or f.shape[0] == 0:
        raise ValueError("Faces must have nonempty shape (F, 3).")
    if f.is_floating_point() or f.is_complex() or f.dtype == torch.bool:
        raise ValueError("Faces must contain integer vertex indices.")

    f = f.to(torch.long)
    if (f < 0).any() or (f >= wm_raw.shape[0]).any():
        raise ValueError("Face indices are outside the vertex array.")

    wm = wm_raw.to(torch.float64)
    sp = sp_raw.to(torch.float64)
    if not torch.isfinite(wm).all() or not torch.isfinite(sp).all():
        raise ValueError("Surface coordinates must be finite.")

    # 1. Exact training shear loss (evaluated in float32 if inputs are non-float)
    wm_loss = wm_raw if wm_raw.is_floating_point() else wm_raw.to(torch.float32)
    sp_loss = sp_raw.to(wm_loss.dtype)
    shear_loss_mean = float(
        shear_loss(vertices_wm=wm_loss, vertices_sp=sp_loss, faces=f, reduction="mean").item()
    )

    # 2. Triangle areas and degeneracy masks
    def _geometry(vertices):
        tri = vertices[f]
        e1 = tri[:, 1] - tri[:, 0]
        e2 = tri[:, 2] - tri[:, 0]
        twice_area = torch.linalg.vector_norm(torch.linalg.cross(e1, e2), dim=-1)
        area = 0.5 * twice_area
        max_edge_sq = torch.stack(
            [e1.square().sum(-1), e2.square().sum(-1), (e2 - e1).square().sum(-1)],
            dim=-1,
        ).amax(-1)
        valid = (area > area_eps) & (twice_area > shape_eps * max_edge_sq)
        return e1, e2, twice_area, area, valid

    e1w, e2w, aw2, area_wm, valid_wm = _geometry(wm)
    e1s, e2s, as2, area_sp, valid_sp = _geometry(sp)
    valid_shape = valid_wm & valid_sp

    # 3. Intrinsic 2D deformation gradient and stretch anisotropy on valid triangles
    if valid_shape.any():
        def _intrinsic_matrix(e1, e2, twice_area):
            length = torch.linalg.vector_norm(e1, dim=-1)
            x2 = (e1 * e2).sum(-1) / length
            height = twice_area / length
            return torch.stack(
                [
                    torch.stack([length, x2], -1),
                    torch.stack([torch.zeros_like(length), height], -1),
                ],
                -2,
            )

        dw = _intrinsic_matrix(e1w[valid_shape], e2w[valid_shape], aw2[valid_shape])
        ds = _intrinsic_matrix(e1s[valid_shape], e2s[valid_shape], as2[valid_shape])
        deformation = torch.linalg.solve(
            dw.transpose(-1, -2), ds.transpose(-1, -2)
        ).transpose(-1, -2)

        singular_values = torch.linalg.svdvals(deformation)
        anisotropy = singular_values[:, 0] / (singular_values[:, 1] + 1e-12)
        finite_aniso = anisotropy[torch.isfinite(anisotropy)]
        stretch_anisotropy_mean = (
            float(finite_aniso.mean().item()) if finite_aniso.numel() > 0 else float("nan")
        )
    else:
        stretch_anisotropy_mean = float("nan")

    total_wm = float(area_wm.sum().item())
    total_sp = float(area_sp.sum().item())

    return {
        "shear_loss_mean": shear_loss_mean,
        "stretch_anisotropy_mean": stretch_anisotropy_mean,
        "total_area_ratio": total_sp / total_wm if total_wm > 0 else float("nan"),
        "pct_invalid_shape": float(100.0 * (~valid_shape).to(torch.float64).mean().item()),
    }



########################################################
#### SURFACE ENDPOINT METRICS -- FOR TRAJECTORY MODEL
########################################################
def compute_native_path_metrics(
    all_surfaces,
    hemi,
    affine_orig,
    return_traj=False,
):
    """Map surface trajectory to native space and compute trajectory metrics.

    When return_traj=True, returns (traj_native, metrics_dict).
    Otherwise returns metrics_dict.
    """
    if torch.is_tensor(all_surfaces):
        traj = all_surfaces.detach().cpu().numpy().copy()
    else:
        traj = np.asarray(all_surfaces).copy()

    if traj.ndim == 4:
        traj = traj[:, 0]

    num_steps, num_verts, _ = traj.shape
    N = num_steps - 1
    h = 1.0 / N

    # ------- 1. MAP ALL SURFACES TO NATIVE SPACE -------
    traj = traj * 112.0 + np.array([56.0, 112.0, 80.0], dtype=traj.dtype)
    if hemi != "right":
        traj[:, :, 0] += 64.0

    traj_native = apply_affine(traj.reshape(-1, 3), affine_orig).reshape(
        num_steps, num_verts, 3
    )

    # ------- 2. RECOVER VELOCITIES & STEP METRICS IN NATIVE UNITS -------
    velocities = np.diff(traj_native, axis=0) / h
    speed_squared = np.sum(velocities ** 2, axis=-1)
    speed = np.linalg.norm(velocities, axis=-1)

    energy_per_vertex = np.sum(0.5 * h * speed_squared, axis=0)
    path_length_per_vertex = np.sum(h * speed, axis=0)
    excess_energy_per_vertex = np.maximum(
        energy_per_vertex - 0.5 * path_length_per_vertex ** 2, 0.0
    )

    metrics = {
        "kinetic_energy_mean": float(np.mean(energy_per_vertex)),
        "excess_energy_mean": float(np.mean(excess_energy_per_vertex)),
        # Full per-vertex arrays
        "kinetic_energy_per_vertex": energy_per_vertex,
        "excess_energy_per_vertex": excess_energy_per_vertex,
    }

    return (traj_native, metrics) if return_traj else metrics

