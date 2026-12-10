########################################################################
###### Utility functions
###### Refer to https://github.com/m-qiang/CoTAN or
######          https://github.com/m-qiang/CoSeg for more code inspirations
########################################################################

import torch
import numpy as np
from pytorch3d.ops import sample_points_from_meshes
from pytorch3d.structures import Meshes, Pointclouds
from pytorch3d.loss.point_mesh_distance import _PointFaceDistance

point_face_distance = _PointFaceDistance.apply


def adjacency(f):
    """Compute the adjacency matrix given the mesh faces"""
    with torch.no_grad():
        nv = f.max().item()+1
        e = torch.cat([f[0,:,[0,1]],
                       f[0,:,[1,2]],
                       f[0,:,[2,0]]], dim=0).T
        # adjacency matrix
        adj_matrix = torch.sparse_coo_tensor(indices=e, values=torch.ones_like(e[0]).float(),
                                             size=(nv, nv), check_invariants=True).unsqueeze(0)
        # number of neighbors for each vertex
        adj_degree = torch.sparse.sum(adj_matrix, dim=-1).to_dense().unsqueeze(-1)
    return adj_matrix, adj_degree


def edge_to_face(f):
    """find the adjacent two faces of each edge"""
    edge = torch.cat([f[0, :, [0, 1]],
                      f[0, :, [1, 2]],
                      f[0, :, [2, 0]]], axis=0)  # (2|E|, 2)
    nf = f.shape[1]
    # map the edge to its belonging face
    fid = torch.arange(nf).to(f.device)
    e2f = torch.cat([fid] * 3)  # (2|E|, 2)

    edge = edge.cpu().numpy()
    # sort the edge such that v_i < v_j
    edge = np.sort(edge, axis=-1)
    # sort the edge to find the correspondence
    # between e_ij and e_ji
    eid = np.lexsort((edge[:, 1], edge[:, 0]))  # (2|E|)

    # map edge to its adjacent two faces
    e2f = e2f[eid].reshape(-1, 2)  # (|E|, 2)
    return e2f


def compute_vert_normal(v, f):
    """
    Compute the normal of each vertex based on pytorch3d.structures.meshes.
    For original code please see _compute_vertex_normals function in:
    - https://pytorch3d.readthedocs.io/en/latest/_modules/pytorch3d/structures/meshes.html
    """

    n_v = torch.zeros_like(v)  # normals of vertices
    v_f = v[:, f[0]]

    # compute normals of faces
    n_f_0 = torch.cross(v_f[:, :, 1] - v_f[:, :, 0], v_f[:, :, 2] - v_f[:, :, 0], dim=2)
    n_f_1 = torch.cross(v_f[:, :, 2] - v_f[:, :, 1], v_f[:, :, 0] - v_f[:, :, 1], dim=2)
    n_f_2 = torch.cross(v_f[:, :, 0] - v_f[:, :, 2], v_f[:, :, 1] - v_f[:, :, 2], dim=2)

    # sum the faces normals
    n_v = n_v.index_add(1, f[0, :, 0], n_f_0)
    n_v = n_v.index_add(1, f[0, :, 1], n_f_1)
    n_v = n_v.index_add(1, f[0, :, 2], n_f_2)

    n_v = n_v / (torch.norm(n_v, dim=-1).unsqueeze(-1) + 1e-12)

    return n_v


def compute_face_normal(v, f):
    """
    compute the normal of each face
    """
    v_f = v[:, f[0]]
    # compute normals of faces
    n_f = torch.cross(v_f[:, :, 1] - v_f[:, :, 0], v_f[:, :, 2] - v_f[:, :, 0], dim=2)
    n_f = n_f / (torch.norm(n_f, dim=-1).unsqueeze(-1) + 1e-12)
    return n_f


def compute_mesh_distance(
        v_pred, v_gt, f_pred, f_gt, n_pts=100000, seed=10086):
    """ Compute average symmetric surface distance (ASSD) and Hausdorff distance (HD). """

    mesh_pred = Meshes(verts=list(v_pred), faces=list(f_pred))
    mesh_gt = Meshes(verts=list(v_gt), faces=list(f_gt))
    pts_pred = sample_points_from_meshes(mesh_pred, num_samples=n_pts)
    pts_gt = sample_points_from_meshes(mesh_gt, num_samples=n_pts)
    pcl_pred = Pointclouds(pts_pred)
    pcl_gt = Pointclouds(pts_gt)

    x_dist = point_to_mesh_dist(pcl_pred, mesh_gt)
    y_dist = point_to_mesh_dist(pcl_gt, mesh_pred)

    assd = (x_dist.mean().item() + y_dist.mean().item()) / 2

    x_quantile = torch.quantile(x_dist, 0.9).item()
    y_quantile = torch.quantile(y_dist, 0.9).item()
    hd = max(x_quantile, y_quantile)

    return assd, hd


def taubin_smooth(vert, face, lambd=0.5, mu=-0.53, n_iters=1):
    """
    Taubin mesh smoothing.
    Refer to https://github.com/m-qiang/CoSeg/blob/main/utils/mesh.py#L361 for original code

    Inputs:
    - vert: input mesh vertices, (1,|V|,3) torch.Tensor
    - face: input mesh faces, (1,|F|,3) torch.LongTensor
    - lambd: strength of mesh smoothing [0,1]
    - mu: strength of mesh smoothing [-1,0]
    - n_iters: number of mesh smoothing iterations

    Returns:
    - vert: smoothed mesh vertices, (1,|V|,3) torch.Tensor
    """
    L = laplacian(face)
    for n in range(n_iters):
        vert = vert - mu * L.bmm(vert)
        vert = vert - lambd * L.bmm(vert)
    return vert


def loss_wm_outside_subplate(vert_wm, faces_wm, vert_subplate):
    """Penalizes subplate vertices when they extend outside the white matter surface."""

    ## 1. Calculate dot product between displacement vectors (WM->subplate) and white surface normals
    disp_wm_to_subplate = vert_subplate - vert_wm
    disp_wm_to_subplate = disp_wm_to_subplate / (torch.norm(disp_wm_to_subplate, dim=-1).unsqueeze(-1) + 1e-12) # (B, N, 3)

    ## 2. Compute WM surface vertex normals
    normals_wm = compute_vert_normal(vert_wm, faces_wm)

    ## 3. Compute dot product between displacement vectors and wm surface normals
    dot_products = (normals_wm * disp_wm_to_subplate).sum(-1) # (B, N,)

    ## 4. Penalise only if subplate is outside (dot > 0)
    loss = torch.relu(dot_products).mean()

    return loss


def shrinkage_loss(vert_wm, faces_wm, vert_subplate):
    """
    Encourage the corresponding WM-to-subplate displacement to follow
    the inward WM-normal direction.

    Assumes WM normals point outwards.
    """

    # Direction from WM towards the corresponding subplate vertex
    disp_wm_to_subplate = vert_subplate - vert_wm
    disp_wm_to_subplate = disp_wm_to_subplate / (torch.norm(disp_wm_to_subplate, dim=-1).unsqueeze(-1) + 1e-12)

    # Outward WM normals
    normals_wm = compute_vert_normal(vert_wm, faces_wm)

    # The desired shrinking direction is opposite to the outward normal
    inward_normals_wm = -normals_wm

    # Compute dot product between displacement vectors and wm inward surface normals
    dot_products = torch.sum(inward_normals_wm * disp_wm_to_subplate, dim=-1) # (N,)

    # Minimum is 0 when displacement and inward normal are aligned
    shrink_loss_ = (1 - dot_products).mean()

    return shrink_loss_


def laplacian(face):
    """
    Compute Laplacian matrix.
    Refer to https://github.com/m-qiang/CoSeg/blob/main/utils/mesh.py#L206 for original code

    Inputs:
    - face: input mesh faces, (1,|F|,3) torch.LongTensor

    Returns:
    - L: Laplacian matrix, (1,|V|,|V|) torch.sparse.Tensor
    """
    nv = face.max().item() + 1
    edge = torch.cat([face[0, :, [0, 1]],
                      face[0, :, [1, 2]],
                      face[0, :, [2, 0]]], dim=0).T
    # adjacency matrix A
    A = torch.sparse_coo_tensor(
        indices=edge, values=torch.ones_like(edge[0]).float(), size=(nv, nv), check_invariants=True).unsqueeze(0)

    # number of neighbors for each vertex
    degree = torch.sparse.sum(A, dim=-1).to_dense()[0]
    weight = 1. / degree[edge[0]]
    # normalized adjacency matrix
    A_hat = torch.sparse_coo_tensor(
        indices=edge, values=weight, size=(nv, nv), check_invariants=True).unsqueeze(0)

    # normalized degree matrix, i.e., identity matrix
    # set the diagonal entries to one
    self_edge = torch.arange(nv)[None].repeat([2, 1]).to(face.device)
    D_hat = torch.sparse_coo_tensor(
        indices=self_edge, values=torch.ones_like(self_edge[0]).float(),
        size=(nv, nv), check_invariants=True).unsqueeze(0)
    L = D_hat - A_hat
    return L


def point_to_mesh_dist(pcls, meshes):
    """
    Compute point to mesh distance based on pytorch3d.loss.point_mesh_face_distance.
    For original code please see:
    - https://pytorch3d.readthedocs.io/en/latest/_modules/pytorch3d/loss/point_mesh_distance.html
    """

    points = pcls.points_packed()  # (P, 3)
    points_first_idx = pcls.cloud_to_packed_first_idx()
    max_points = pcls.num_points_per_cloud().max().item()

    # packed representation for faces
    verts_packed = meshes.verts_packed()
    faces_packed = meshes.faces_packed()
    tris = verts_packed[faces_packed]  # (T, 3, 3)
    tris_first_idx = meshes.mesh_to_faces_packed_first_idx()
    max_tris = meshes.num_faces_per_mesh().max().item()

    # point to face distance: shape (P,)
    point_to_face = point_face_distance(
        points, points_first_idx, tris, tris_first_idx, max_points
    )
    return point_to_face.sqrt()


def apply_affine(vert, affine):
    """
    Apply affine transformation to surface vertices.

    For original code please see: https://github.com/m-qiang/dhcp-dl-neonatal/blob/main/utils/mesh.py

    Inputs:
    :param vert: mesh vertices, (|V|,3) numpy.array
    :param affine: affine matrix, (4,4) numpy.array

    :return: vertices after affine transform, (|V|,3) numpy.array
    """
    return vert @ affine[:3, :3].T + affine[:3, -1]