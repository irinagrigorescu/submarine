########################################################################
###### IRINA GRIGORESCU
######
###### This trains Submarine using images as input
###### Also refer to https://github.com/m-qiang/CoTAN and
######               https://github.com/m-qiang/CoSeg for code that inspired this work
########################################################################

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pytorch3d.loss import chamfer_distance

import os
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
import nibabel as nib
import argparse
import logging
from src.networks import CoTAN_Trajectory, CoTAN
from src.util import (
    adjacency, edge_to_face, apply_affine,
    compute_vert_normal, compute_face_normal, compute_mesh_distance,
    taubin_smooth, loss_wm_outside_subplate, shrinkage_loss,
)
from src.biomechanical import shear_loss
from src.io import save_gifti_surface
from src.augmentations import (
    oversample_factor, apply_rigid_transform, apply_image_transform, validation_transforms_dhcp
)
from src.schedulers import get_training_weights_wkinetic_wshear

###########################################################################
# SOME USER DEFINED VARIABLES
###########################################################################
TARGET_PLOTTING_EPOCHS = {0, 10, 20, 30, 50, 70, 100, 150, 180, 200, 250, 300}


def save_intermediary_results(vert_, faces_, vol_, affine_, save_path_surf_, save_path_vol_, surf_hemi_, surf_type_):
    # Apply affine to vertices
    vert_ = vert_ * 112 + [56, 112, 80]
    if surf_hemi_ == "CortexLeft" or surf_hemi_ == "left":
        vert_[:, 0] = vert_[:, 0] + 64
    vert_ = apply_affine(vert_, affine_)

    # Save surface
    save_gifti_surface(vert_, faces_, save_path_surf_,
                       surf_hemi=surf_hemi_, surf_type=surf_type_)
    # Save volume
    vol_temp_ = np.zeros((vol_.shape[0] * 2, vol_.shape[1], vol_.shape[2]))
    vol_temp_[:vol_.shape[0], :, :] = vol_.astype(np.float32)
    vol_temp_[vol_.shape[0]:, :, :] = vol_.astype(np.float32)
    img_save = nib.Nifti1Image(vol_temp_, affine_)
    nib.save(img_save, save_path_vol_)


class SurfDataset(Dataset):
    """
    Lazily loads volumes and ground-truth surfaces.

    Only paths and lightweight metadata are retained in memory.
    Template vertices/faces are preprocessed once because they are
    shared by every subject.
    """

    def __init__(
            self,
            samples,
            surf_hemi,
            vol_mni_affine,
            template_vertices,
            template_faces,
    ):
        super().__init__()

        self.samples = samples
        self.surf_hemi = surf_hemi
        self.vol_mni_affine_inv = np.linalg.inv(vol_mni_affine)

        # Preprocess the shared input template only once.
        v_in = np.asarray(template_vertices, dtype=np.float32).copy()
        f_in = np.asarray(template_faces, dtype=np.int64).copy()

        v_in = apply_affine(v_in, self.vol_mni_affine_inv).astype(
            np.float32,
            copy=False,
        )

        # Reverse face orientation.
        f_in = f_in[:, [2, 1, 0]].copy()

        if surf_hemi == "left":
            v_in[:, 0] -= 70
            v_in[:, 1] -= 4
            v_in[:, 2] -= 4
        elif surf_hemi != "right":
            raise ValueError(
                f"surf_hemi must be 'left' or 'right', got {surf_hemi!r}"
            )

        v_in = (
                (v_in - np.array([56, 112, 80], dtype=np.float32)) / 112.0
        ).astype(np.float32, copy=False)

        # These tensors are small and shared by all samples.
        self.v_in = torch.from_numpy(v_in)
        self.f_in = torch.from_numpy(f_in)

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _load_volume(path):
        """
        Load directly as float32.

        Using get_fdata(dtype=np.float32) avoids first constructing
        a float64 volume, which would temporarily double memory use.
        """
        image = nib.load(path, mmap=True)
        volume = image.get_fdata(
            dtype=np.float32,
            caching="unchanged",
        )
        return image, volume

    def __getitem__(self, index):
        sample = self.samples[index]

        # --------------------------------------------------
        # Lazily load the two subject-specific volumes
        # --------------------------------------------------
        vol_img, vol = self._load_volume(sample["img_wm_path"])

        # Copy the cropped arrays so the full-volume arrays can be
        # released after this method returns.
        if self.surf_hemi == "left":
            vol = np.ascontiguousarray(vol[88:], dtype=np.float32)
        else:
            vol = np.ascontiguousarray(vol[:88], dtype=np.float32)

        # --------------------------------------------------
        # Lazily load and preprocess the GT surface
        # --------------------------------------------------
        surf_gt = nib.load(sample["surf_path"])

        v_gt = np.asarray(
            surf_gt.agg_data("pointset"),
            dtype=np.float32,
        ).copy()

        f_gt = np.asarray(
            surf_gt.agg_data("triangle"),
            dtype=np.int64,
        )

        v_gt = apply_affine(
            v_gt,
            np.linalg.inv(vol_img.affine),
        ).astype(np.float32, copy=False)

        f_gt = f_gt[:, [2, 1, 0]].copy()

        if self.surf_hemi == "left":
            v_gt[:, 0] -= 64

        v_gt = (
                (v_gt - np.array([56, 112, 80], dtype=np.float32)) / 112.0
        ).astype(np.float32, copy=False)

        # --------------------------------------------------
        # Convert to tensors
        # --------------------------------------------------
        vol = torch.from_numpy(vol)
        v_gt = torch.from_numpy(np.ascontiguousarray(v_gt))
        f_gt = torch.from_numpy(np.ascontiguousarray(f_gt))

        age = torch.tensor(
            [(sample["scan_age"] - 20.0) / 20.0],
            dtype=torch.float32,
        )

        affine_mat = np.asarray(vol_img.affine, dtype=np.float32)

        return (
            vol,
            self.v_in,
            v_gt,
            self.f_in,
            f_gt,
            age,
            sample["subid"],
            affine_mat,
        )


def load_data(args, data_split="train"):
    """
    Construct a lazy-loading surface dataset.

    No subject-specific volumes or surfaces are loaded here.
    """
    data_name = args.data_name
    tsv_path = args.tsv_path
    surf_type = args.surf_type
    surf_hemi = args.surf_hemi

    if surf_type != "subplate":
        raise ValueError(
            f"Unsupported surface type: {surf_type!r}"
        )

    if surf_hemi not in {"left", "right"}:
        raise ValueError(
            f"surf_hemi must be 'left' or 'right', got {surf_hemi!r}"
        )

    # --------------------------------------------------
    # Read dataset information
    # --------------------------------------------------
    tsv_file = os.path.join(
        tsv_path,
        f"{data_split}_subplate_extraIterMB.tsv",
    )
    data_info = pd.read_csv(tsv_file, sep="\t")

    print(f"BEFORE OVERSAMPLING: {len(data_info)} from {tsv_file}")

    # --------------------------------------------------
    # Build lightweight sample descriptions
    # --------------------------------------------------
    base_samples = []

    for _, row in tqdm(
            data_info.iterrows(),
            total=len(data_info),
            desc=f"Checking {data_split} paths",
    ):
        subid = str(row["subject_id"])
        scan_age = float(row["scan_age"])

        img_wm_path = str(row["img_wm_path"])

        surf_path = (
            str(row["subplate_L"])
            if surf_hemi == "left"
            else str(row["subplate_R"])
        )

        missing = False

        if not os.path.exists(img_wm_path):
            print("Missing T2w image:", img_wm_path)
            missing = True

        if not os.path.exists(surf_path):
            print("Missing surface:", surf_path)
            missing = True

        if missing:
            continue

        base_samples.append(
            {
                "subid": subid,
                "scan_age": scan_age,
                "img_wm_path": img_wm_path,
                "surf_path": surf_path,
            }
        )

    # --------------------------------------------------
    # Oversample by duplicating only metadata dictionaries
    # --------------------------------------------------
    samples = []

    for sample in base_samples:
        if data_split == "train":
            factor = oversample_factor(sample["scan_age"])
        else:
            factor = 1

        # Each entry contains only paths and scalar metadata.
        samples.extend([sample] * factor)

    print(f"VALID SUBJECTS:       {len(base_samples)}")
    print(f"AFTER OVERSAMPLING:   {len(samples)}")

    # --------------------------------------------------
    # Load the shared template data once
    # --------------------------------------------------
    template_folder = "./templates-SuDCoTAN"

    vol_mni_path = os.path.join(
        template_folder,
        "dhcp_fetal_week36_t2w.nii.gz",
    )

    surf_in_path = os.path.join(
        template_folder,
        f"week36_{surf_hemi}_vinflated_symmetry_affine.ico6.surf.gii",
    )

    vol_mni = nib.load(vol_mni_path)
    surf_in = nib.load(surf_in_path)

    template_vertices = surf_in.agg_data("pointset")
    template_faces = surf_in.agg_data("triangle")

    return SurfDataset(
        samples=samples,
        surf_hemi=surf_hemi,
        vol_mni_affine=vol_mni.affine,
        template_vertices=template_vertices,
        template_faces=template_faces,
    )


def train_loop(args):
    # ------ Load arguments ------
    model_path = args.model_path  # path to save the model checkpoints
    surf_type = args.surf_type  # subplate
    surf_hemi = args.surf_hemi  # left or right
    data_name = args.data_name  # dhcp
    tag = args.tag  # identity of experiments
    device = torch.device(args.device)
    n_epoch = args.n_epoch  # training epochs
    lr = args.lr  # learning rate (start of lr schedule)
    step_size = args.step_size  # step size for integration

    intermediate_folder = args.intermediate_folder  # folder where to save some data

    # ------ Create folders if it doesn't exist ------
    os.makedirs(model_path, exist_ok=True)
    os.makedirs(intermediate_folder, exist_ok=True)

    # import sys
    # sys.exit(0)

    # ------ Weight-scheduler config (feeds get_training_weights) ------
    loading_pretrained = args.loading_pretrained  # bool: this run resumes from a pretrained checkpoint

    # -- schedule start values (also used as-is when loading_pretrained=False, epoch=0) --
    weight_lap_start = args.weight_lap  # weight for lap loss (start)
    weight_edge_start = args.weight_edge  # weight for edge loss (start)
    weight_nc_start = args.weight_nc  # weight for nc loss (start)
    weight_shrink_start = args.weight_shrink  # weight for shrinking loss (start)
    weight_kinetic_start = args.weight_kinetic  # weight for kinetic loss (start)
    weight_shear_start = args.weight_shear  # weight for shear loss (start)

    # -- schedule end values (also used directly when loading_pretrained=True) --
    lr_end = args.lr_end
    weight_lap_end = args.weight_lap_end
    weight_edge_end = args.weight_edge_end
    weight_nc_end = args.weight_nc_end
    weight_shrink_end = args.weight_shrink_end
    weight_kinetic_end = args.weight_kinetic_end
    weight_shear_end = args.weight_shear_end

    # -- number of epochs to artificially shrink --
    subplate_artificial_shrink_epochs = args.subplate_artificial_shrink_epochs

    # ------ Weights for network ------
    M = args.n_svf  # number of velocity fields
    R = args.n_res  # number of resolutions

    # Track best validation loss for saving best model
    best_valid_chamfer = float("inf")
    best_valid_kinetic = float("inf")
    best_valid_biomechanical = float("inf")

    # Store train and valid metrics
    all_metrics = {
        "train": {k: [] for k in ["shrink_loss", "wmoutsp_loss", "nc_loss", "biomechanical_loss",
                                  "kinetic_loss", "edge_loss", "lap_loss", "recon_loss", "total_loss"]},
        "valid": {k: [] for k in ["chamfer", "assd", "hd", "kinetic", "biomechanical"]},
        "weights": {k: [] for k in ["lr", "weight_lap", "weight_edge", "weight_nc",
                                    "weight_shrink", "weight_kinetic", "weight_shear"]}}

    if surf_type == "subplate":
        layers = [16, 32, 64, 64, 64]  # number of channels for each layer
    else:
        raise ValueError("Unsupported surface type")

    # ------ start training logging ------
    logging.basicConfig(filename=model_path + '/log_' + data_name + '_' + surf_hemi \
                                 + '_' + surf_type + '_' + tag + '.log',
                        level=logging.INFO, format='%(asctime)s %(message)s')

    # ------ load dataset ------
    logging.info("Constructing lazy datasets...")
    trainset = load_data(args, data_split='train')  # todo: change here
    validset = load_data(args, data_split='valid')

    trainloader = DataLoader(trainset, batch_size=1, shuffle=True, num_workers=0, pin_memory=False)
    validloader = DataLoader(validset, batch_size=1, shuffle=False, num_workers=0, pin_memory=False)

    # ------ choose subject to print from validation ------
    subject_choice = ["sub-CC00947XX24_ses-22331"]  # 33.14w  (valid)

    # ------ pre-compute for loss ------
    if surf_type == "subplate":
        # Get f_in -- the template surface data which is singular, so just load its faces
        _, _, _, f_in, _, _, _, _ = next(iter(trainloader))
        f_in = f_in.to(device)
        # Calculate e2f for normal consistency loss
        e2f = edge_to_face(f_in)
        # Calculate adj matrix and degree for laplacian loss
        adj_matrix, adj_degree = adjacency(f_in)
        # Calculate edge_in for edge length loss
        edge_in = torch.cat([f_in[0, :, [0, 1]],
                             f_in[0, :, [1, 2]],
                             f_in[0, :, [2, 0]]], dim=0).T

    # ------ input integration time sequence ------
    T = torch.arange(1. / step_size).to(device).unsqueeze(1) * step_size

    # ------ initialize model ------
    logging.info("initalize subplate model ...")
    model = CoTAN_Trajectory(layers=layers, M=M, R=R, device=device).to(device)

    # -------------- LOAD PRE-TRAINED MODELS
    if loading_pretrained:
        print("LOADING PRE-TRAINED SUBMARINE NETWORK")
        to_load = f"./models-Submarine/dhcp_{surf_hemi}_subplate_Submarine-wKinetic-wShear.pt"
        model.load_state_dict(torch.load(to_load, map_location=device))
        logging.info(f"\n\nSuccessfully pre-loaded the model weights\n")
        print(f"SUCCESS loading {to_load}")

    # -------------- optimiser
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # ------ for subplate preload model trained on fetal WM surface data ------
    #        this model will then be used to create the input surface data for the subplate network
    if surf_type == "subplate":
        precompute_forloss_subplate = False
        wm_sudcotan = CoTAN(layers=[16, 32, 64, 128, 128], M=M, R=R, device=device).to(device)

        # BELOW we load the previously trained SUDCOTAN WM model
        to_load = f"./models-WM-SuDCoTAN/dhcp_{surf_hemi}_white_SuDCoTAN-ico6-MB.pt"
        wm_sudcotan.load_state_dict(torch.load(to_load, map_location=device))

    # ------ print some info ------
    logging.info(f"\n\nINFO AT THE START\nlr = {lr}, step_size = {step_size}, M = {M}, R = {R}")
    logging.info(f"weight_lap = {weight_lap_start}, weight_edge = {weight_edge_start}, weight_nc = {weight_nc_start}, "
                 f"weight_shrink = {weight_shrink_start}, weight_kinetic = {weight_kinetic_start}, weight_shear = {weight_shear_start}\n\n")

    # ------ training loop EPOCHS ------
    logging.info("start training ...")

    for epoch in tqdm(range(n_epoch + 1)):
        # ------ store some metrics ------
        avg_total_loss = []
        avg_nc_loss, avg_edge_loss, avg_lap_loss, \
            avg_recon_loss, avg_shrink_loss, avg_wmoutsp_loss, avg_biomechanical_loss, avg_kinetic_loss = [], [], [], [], [], [], [], []

        # ------------------ START WEIGHT SCHEDULER ------------------
        weights = get_training_weights_wkinetic_wshear(
            epoch=epoch,
            surf_type=surf_type,
            loading_pretrained=loading_pretrained,
            total_epochs=n_epoch,
            n_epochs_keep_weights=subplate_artificial_shrink_epochs,
            # lr schedule
            lr_start=lr,
            lr_end=lr_end,
            # weight_lap schedule
            w_lap_start=weight_lap_start,
            w_lap_end=weight_lap_end,
            # weight_edge schedule
            w_edge_start=weight_edge_start,
            w_edge_end=weight_edge_end,
            # weight_nc schedule
            w_nc_start=weight_nc_start,
            w_nc_end=weight_nc_end,
            # weight_shrink schedule
            w_shrink_start=weight_shrink_start,
            w_shrink_end=weight_shrink_end,
            # weight_kinetic schedule
            w_kinetic_start=weight_kinetic_start,
            w_kinetic_end=weight_kinetic_end,
            # weight_shear schedule
            w_shear_start=weight_shear_start,
            w_shear_end=weight_shear_end
        )

        lr_ = weights["lr"]
        weight_lap = weights["weight_lap"]
        weight_edge = weights["weight_edge"]
        weight_nc = weights["weight_nc"]
        weight_shrink = weights["weight_shrink"]
        weight_kinetic = weights["weight_kinetic"]
        weight_shear = weights["weight_shear"]

        # ---- Keep optimizer lr in sync with the schedule every epoch ----
        for g in optimizer.param_groups:
            g["lr"] = lr_

        # ------ Logging ------
        logging.info(
            f"Epoch {epoch}: lr={optimizer.param_groups[0]['lr']:.7f}\n"
            f"weight_lap={weight_lap:.5f}, weight_edge={weight_edge:.5f}, "
            f"weight_nc={weight_nc:.5f}, weight_shrink={weight_shrink:.5f}, "
            f"weight_kinetic={weight_kinetic:.5f}"
            f"weight_shear={weight_shear:.5f}"
        )

        # ------ Storing the weights ------
        all_metrics["weights"]["lr"].append(optimizer.param_groups[0]['lr'])
        all_metrics["weights"]["weight_lap"].append(weight_lap)
        all_metrics["weights"]["weight_edge"].append(weight_edge)
        all_metrics["weights"]["weight_nc"].append(weight_nc)
        all_metrics["weights"]["weight_shrink"].append(weight_shrink)
        all_metrics["weights"]["weight_kinetic"].append(weight_kinetic)
        all_metrics["weights"]["weight_shear"].append(weight_shear)

        # ------------------ END   WEIGHT SCHEDULER ------------------

        # ------------------ TRAINING ------------------
        # ------ training loop SUBJECTS ------
        for idx, data in enumerate(trainloader):

            # todo: change here to run all - stopped early to test code
            if idx > 2: continue

            # load data
            vol_in_, v_in, v_gt, f_in, f_gt, age, subid, affine_subject = data
            v_in = v_in.to(device)  # vertices TEMPLATE
            f_in = f_in.to(device)  # faces    TEMPLATE
            v_gt = v_gt.to(device)  # vertices SUBJECT
            f_gt = f_gt.to(device)  # faces    SUBJECT
            age = age.repeat(int(1. / step_size), 1).to(device)
            affine_subject = affine_subject[0].cpu().data.numpy()

            # ------------------ NO AUGMENTATION - USED FOR WMCOTAN ------------------
            vol_in_noaug = validation_transforms_dhcp({"image": vol_in_[0]})["image"][None].to(device).float()

            # ------------------ START TRAINING WITH AUGMENTED DATA ------------------
            # zero grad the optimizer
            optimizer.zero_grad()

            # ------ For subplate first get WM from pre-trained network
            #        when training for subplate first pass input through wm model
            #        then use the predicted white surface as the input to the subplate model
            if surf_type == "subplate":
                vert_in = v_in[0].cpu().data.numpy().copy()  # vertices TEMPLATE
                face_in = f_in[0].cpu().data.numpy().copy()  # faces    TEMPLATE

                vert_in = torch.Tensor(vert_in[None]).to(device)  # vertices TEMPLATE
                face_in = torch.LongTensor(face_in[None]).to(device)  # faces    TEMPLATE

                # ------ pass through pre-trained cotan to get wm vertices ------
                with torch.no_grad():
                    # get wm vertices -- but pass through the unaugmented version
                    vert_wm = wm_sudcotan(vert_in, T, age, vol_in_noaug)
                    # smooth them
                    vert_wm = taubin_smooth(vert_wm, face_in, n_iters=10)

                v_in = torch.Tensor(vert_wm.cpu().data.numpy().copy()).to(device)  # vertices WM
                f_in = torch.LongTensor(face_in.cpu().data.numpy().copy()).to(device)  # faces    WM

                # ------ pre-compute for loss ------
                #        do it only once
                if not precompute_forloss_subplate:
                    # Calculate e2f for normal consistency loss
                    e2f = edge_to_face(f_in)
                    # Calculate adj matrix and degree for laplacian loss
                    adj_matrix, adj_degree = adjacency(f_in)
                    # Calculate edge_in for edge length loss
                    edge_in = torch.cat([f_in[0, :, [0, 1]],
                                         f_in[0, :, [1, 2]],
                                         f_in[0, :, [2, 0]]], dim=0).T
                    precompute_forloss_subplate = True

            ################################################### DATA AUGMENTATION
            # ------------------ RIGID ROTATION AUGMENTATION ------------------
            vol_in, v_in, v_gt = apply_rigid_transform(vol_in_, v_in, v_gt, device, max_deg=5.0, prob=0.8)

            # ------------------ IMAGE AUGMENTATION ------------------
            vol_in = apply_image_transform(vol_in, device)
            ################################################### END DATA AUGMENTATION

            # ------ DO PREDICTION OF VERTICES BASED ON INPUT IMAGE AND INPUT TEMPLATE or WM SURFACE ------
            v_pred, kinetic_loss = model(v_in, T, age, vol_in, return_kinetic_loss=True)

            # ------ CALCULATE LOSSES ------
            # ------                  LOSSES FOR EITHER WM OR subplate
            ############################################### Calculate NORMAL CONSISTENCY LOSS (TRAIN)
            n_f = compute_face_normal(v_pred, f_in)  # face normal
            nc_loss = (1 - n_f[:, e2f].prod(-2).sum(-1)).mean()

            ############################################### Calculate EDGE LOSS (TRAIN)
            vert_i = v_pred[:, edge_in[0]]
            vert_j = v_pred[:, edge_in[1]]
            edge_loss = ((vert_i - vert_j) ** 2).sum(-1).mean()

            ############################################### Calculate LAPLACIAN LOSS (TRAIN)
            v_lap = v_pred - adj_matrix.bmm(v_pred) / adj_degree
            lap_loss = (v_lap ** 2).sum(-1).mean()

            # ------                  LOSSES FOR        subplate only
            if surf_type == "subplate":
                #### Only do shrinking for nepochs_subplate_shrink worth of epochs
                if loading_pretrained:
                    nepochs_subplate_shrink = -20
                else:
                    nepochs_subplate_shrink = 0 + subplate_artificial_shrink_epochs

                if epoch <= nepochs_subplate_shrink:
                    # pre-training to ensure the white surface shrinks
                    vert_gt_pretrain = v_in.clone()
                    f_gt_pretrain = f_in.clone()

                    precomp = compute_vert_normal(vert_gt_pretrain, f_gt_pretrain)
                    for _ in range(10):  # empirically found this step to be best
                        vert_gt_pretrain -= 0.001 * precomp  # changed it to -= to shrink

                    # recon loss just MSE here
                    recon_loss = 100.0 * nn.MSELoss()(v_pred, vert_gt_pretrain)
                    # the shrink loss
                    extra_loss = recon_loss

                    # make sure the surface deform along normal direction inwards
                    shrink_loss = shrinkage_loss(v_in, f_in, v_pred)
                    # Add the wm outside subplate loss
                    wm_out_sp_loss = loss_wm_outside_subplate(v_in, f_in, v_pred)

                    # shear loss
                    biomechanical_loss = shear_loss(v_in, v_pred, f_in)

                else:
                    # make sure the surface deform along normal direction inwards
                    shrink_loss = shrinkage_loss(v_in, f_in, v_pred)
                    # Add the wm outside subplate loss
                    wm_out_sp_loss = loss_wm_outside_subplate(v_in, f_in, v_pred)

                    # shear loss
                    biomechanical_loss = shear_loss(v_in, v_pred, f_in)

                    # irina: in pial we had single-directional chamfer but i changed it to bi-directional for subplate
                    recon_loss = chamfer_distance(v_gt, v_pred)[0]
                    # the shrink loss
                    extra_loss = shrink_loss * weight_shrink
                    extra_loss += wm_out_sp_loss * weight_shrink

            # total loss
            if surf_type == "subplate":
                loss = 1e4 * (recon_loss + extra_loss + \
                              weight_nc * nc_loss + weight_lap * lap_loss + weight_edge * edge_loss + \
                              weight_kinetic * kinetic_loss + weight_shear * biomechanical_loss)

            # store metrics
            avg_total_loss.append(loss.item())
            avg_nc_loss.append(nc_loss.item())
            avg_edge_loss.append(edge_loss.item())
            avg_lap_loss.append(lap_loss.item())
            avg_recon_loss.append(recon_loss.item())

            if surf_type == "subplate":
                avg_shrink_loss.append(shrink_loss.item())
                avg_wmoutsp_loss.append(wm_out_sp_loss.item())
                avg_kinetic_loss.append(kinetic_loss.item())
                avg_biomechanical_loss.append(biomechanical_loss.item())
            else:
                avg_shrink_loss = [0]
                avg_wmoutsp_loss = [0]
                avg_kinetic_loss = [0]
                avg_biomechanical_loss = [0]

            # optimizer
            loss.backward()
            optimizer.step()

        # ------ STORING TRAINING AVERAGE METRICS PER EPOCH ------
        all_metrics["train"]["nc_loss"].append(np.mean(avg_nc_loss))
        all_metrics["train"]["edge_loss"].append(np.mean(avg_edge_loss))
        all_metrics["train"]["lap_loss"].append(np.mean(avg_lap_loss))
        all_metrics["train"]["recon_loss"].append(np.mean(avg_recon_loss))
        all_metrics["train"]["shrink_loss"].append(np.mean(avg_shrink_loss))
        all_metrics["train"]["wmoutsp_loss"].append(np.mean(avg_wmoutsp_loss))
        all_metrics["train"]["kinetic_loss"].append(np.mean(avg_kinetic_loss))
        all_metrics["train"]["biomechanical_loss"].append(np.mean(avg_biomechanical_loss))
        all_metrics["train"]["total_loss"].append(np.mean(avg_total_loss))

        # ------ logging after it finished going through all the subjects ------
        logging.info("epoch:{}, loss:{}".format(epoch, np.mean(avg_total_loss)))
        logging.info(f"chamfer:{np.mean(avg_recon_loss):.7f}, " +
                     f"kinetic:{np.mean(avg_kinetic_loss):.7f}, " +
                     f"biomech:{np.mean(avg_biomechanical_loss):.7f}, " +
                     f"nc_loss:{np.mean(avg_nc_loss):.7f}, " +
                     f"edge_loss:{np.mean(avg_edge_loss):.7f}, " +
                     f"lap_loss:{np.mean(avg_lap_loss):.7f}")

        # ------------------ VALIDATION ------------------
        if epoch % 10 == 0:  # start validation
            logging.info('------------ validation ------------')
            with torch.no_grad():
                valid_chamfer, valid_assd, valid_hd, valid_kinetic, valid_biomechanical = [], [], [], [], []

                for idx, data in enumerate(validloader):
                    vol_in, v_in, v_gt, f_in, f_gt, age, subid, affine_subject = data
                    v_in = v_in.to(device)
                    f_in = f_in.to(device)
                    v_gt = v_gt.to(device)
                    f_gt = f_gt.to(device)
                    age = age.repeat(int(1. / step_size), 1).to(device)
                    affine_subject = affine_subject[0].cpu().data.numpy()

                    # ------------------ NO AUGMENTATION - USED FOR WMCOTAN ------------------
                    vol_in_noaug = validation_transforms_dhcp({"image": vol_in[0]})["image"][None].to(device).float()

                    if surf_type == "subplate":
                        vert_in = v_in[0].cpu().data.numpy().copy()  # vertices TEMPLATE
                        face_in = f_in[0].cpu().data.numpy().copy()  # faces    TEMPLATE

                        vert_in = torch.Tensor(vert_in[None]).to(device)  # vertices TEMPLATE
                        face_in = torch.LongTensor(face_in[None]).to(device)  # faces    TEMPLATE

                        # ------ pass through pre-trained cotan to get wm vertices ------
                        with torch.no_grad():
                            vert_wm = wm_sudcotan(vert_in, T, age, vol_in_noaug)
                            vert_wm = taubin_smooth(vert_wm, face_in, n_iters=10)

                        v_in = torch.Tensor(vert_wm.cpu().data.numpy().copy()).to(device)  # vertices WM
                        f_in = torch.LongTensor(face_in.cpu().data.numpy().copy()).to(device)  # faces    WM

                    # do prediction
                    v_pred, kinetic_loss = model(v_in, T, age, vol_in_noaug, return_kinetic_loss=True)

                    # compute chamfer distance
                    if surf_type == "subplate":
                        chamfer = chamfer_distance(v_pred, v_gt)[0].item()

                    # compute ASSD and HD
                    # note that this is NOT the final ASSD and HD for the inference,
                    # because the surfaces have not been mapped to its original space
                    assd, hd = compute_mesh_distance(v_pred, v_gt, f_in, f_gt)
                    biomechanical = shear_loss(v_in, v_pred, f_in).item()

                    valid_chamfer.append(1e3 * chamfer)
                    valid_assd.append(1e2 * assd)
                    valid_hd.append(1e2 * hd)
                    valid_kinetic.append(kinetic_loss.item())
                    valid_biomechanical.append(biomechanical)

                    # ------ Save example during validation ------
                    if epoch in TARGET_PLOTTING_EPOCHS and subid[0] in [subject_choice[0]]:
                        # Save
                        if surf_type == "subplate":
                            logging.info(f"Saving subplate surface for epoch {epoch}")
                            # Save surface and t2w volume
                            save_intermediary_results(v_pred[0].cpu().data.numpy(), f_in[0].cpu().data.numpy(),
                                                      vol_in_noaug.cpu().data.numpy()[0, 0], affine_subject,
                                                      f"{intermediate_folder}/subplate_SP_{surf_hemi}_surf_e{epoch}.surf.gii",
                                                      f"{intermediate_folder}/subplate_SP_{surf_hemi}_T2w.nii.gz",
                                                      surf_hemi, "GrayWhite")
                            save_intermediary_results(v_in[0].cpu().data.numpy(), f_in[0].cpu().data.numpy(),
                                                      vol_in_noaug.cpu().data.numpy()[0, 0], affine_subject,
                                                      f"{intermediate_folder}/subplate_WM_{surf_hemi}_surf_e{epoch}.surf.gii",
                                                      f"{intermediate_folder}/subplate_SP_{surf_hemi}_T2w.nii.gz",
                                                      surf_hemi, "GrayWhite")

                # ------ STORING VALID AVERAGE METRICS PER 10 EPOCHs ------
                current_val_chamfer = np.mean(valid_chamfer)
                current_val_biomechanical = np.mean(valid_biomechanical)
                current_val_kinetic = np.mean(valid_kinetic)
                all_metrics["valid"]["chamfer"].append(np.mean(valid_chamfer))
                all_metrics["valid"]["assd"].append(np.mean(valid_assd))
                all_metrics["valid"]["hd"].append(np.mean(valid_hd))
                all_metrics["valid"]["kinetic"].append(np.mean(valid_kinetic))
                all_metrics["valid"]["biomechanical"].append(np.mean(valid_biomechanical))

                # ------ logging after it finished going through all the subjects ------
                logging.info('epoch:{}'.format(epoch))
                logging.info('chamfer:{}'.format(np.mean(valid_chamfer)))
                logging.info('assd:{}'.format(np.mean(valid_assd)))
                logging.info('hd:{}'.format(np.mean(valid_hd)))
                logging.info('kinetic:{}'.format(np.mean(valid_kinetic)))
                logging.info('biomechanical:{}'.format(np.mean(valid_biomechanical)))
                logging.info('params : M:{}|R:{}'.format(M, R))
                logging.info(
                    'weights: w_nc:{}|w_lap:{}|w_edge:{}|w_shrink:{}|w_kinetic|w_shear:{}:{}'.format(weight_nc,
                                                                                                        weight_lap,
                                                                                                        weight_edge,
                                                                                                        weight_shrink,
                                                                                                        weight_kinetic,
                                                                                                        weight_shear))
                logging.info('-------------------------------------')

                # ------ SAVE MODEL METRICS ------
                # save metrics JSON
                saved_metrics = '/' + data_name + '_' + surf_hemi + '_' + surf_type + '_' + tag + '.json'
                with open(model_path + saved_metrics, 'w') as fpp:
                    json.dump(all_metrics, fpp)

                # ------ Track and save the BEST model checkpoint ------
                if current_val_chamfer < best_valid_chamfer and epoch > subplate_artificial_shrink_epochs:
                    best_valid_chamfer = current_val_chamfer
                    best_model_name = f"{data_name}_{surf_hemi}_{surf_type}_{tag}_bestChamfer.pt"
                    torch.save(model.state_dict(), os.path.join(model_path, best_model_name))
                    logging.info(
                        f"--> Saved new best CHAMFER model at epoch {epoch} with Chamfer: {best_valid_chamfer:.6f}")

                # ------ Track and save the BEST model checkpoint ------
                if current_val_kinetic < best_valid_kinetic and epoch > subplate_artificial_shrink_epochs:
                    best_valid_kinetic = current_val_kinetic
                    best_model_name = f"{data_name}_{surf_hemi}_{surf_type}_{tag}_bestKinetic.pt"
                    torch.save(model.state_dict(), os.path.join(model_path, best_model_name))
                    logging.info(
                        f"--> Saved new best KINETIC model at epoch {epoch} with kinetic: {best_valid_kinetic:.6f}")

                # ------ Track and save the BEST model checkpoint ------
                if current_val_biomechanical < best_valid_biomechanical and epoch > subplate_artificial_shrink_epochs:
                    best_valid_biomechanical = current_val_biomechanical
                    best_model_name = f"{data_name}_{surf_hemi}_{surf_type}_{tag}_bestBiomechanical.pt"
                    torch.save(model.state_dict(), os.path.join(model_path, best_model_name))
                    logging.info(
                        f"--> Saved new best BIOMECHANICAL model at epoch {epoch} with shear: {best_valid_biomechanical:.6f}")

                # ------ SAVE MODEL CHECKPOINTS ------
                # save model checkpoints
                if epoch % 50 == 0:
                    saved_model = f"{data_name}_{surf_hemi}_{surf_type}_{tag}_{str(epoch)}epochs.pt"
                    torch.save(model.state_dict(), os.path.join(model_path, saved_model))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Submarine")
    parser.add_argument('--tsv_path', default='./dataset.tsv', type=str, help="path to tsv of the dataset")
    parser.add_argument('--model_path', default='./model/', type=str, help="directory to save the model")
    parser.add_argument('--data_name', default='dhcp', type=str, help="[dhcp, ...]")
    parser.add_argument('--surf_type', default='subplate', type=str, help="[subplate]")
    parser.add_argument('--surf_hemi', default='left', type=str, help="[left, right]")
    parser.add_argument('--device', default="cuda", type=str, help="cuda or cpu")
    parser.add_argument('--tag', default='0000', type=str, help="identity of experiments")
    parser.add_argument('--step_size', default=0.02, type=float, help="integration step size")
    parser.add_argument('--n_epoch', default=300, type=int, help="number of training epochs")
    parser.add_argument('--n_svf', default=4, type=int, help="number of velocity fields")
    parser.add_argument('--n_res', default=3, type=int, help="number of scales")

    # ------ Set this argument to the location of where you would like the experiment to save some intermediate results
    #        while training.
    parser.add_argument('--intermediate_folder', default="./", type=str,
                        help="folder where to save some data while training")

    # ------ Fine-tuning / pretrained control (required by train_loop) ------
    parser.add_argument('--loading_pretrained', action='store_true',
                        help="resume this run from a pretrained checkpoint")

    # ------ Loss weight schedules: start values ------
    parser.add_argument('--lr', default=5e-5, type=float,
                        help="learning rate (schedule start)")
    parser.add_argument('--weight_lap', default=0.5, type=float,
                        help="weight of Laplacian loss (schedule start)")
    parser.add_argument('--weight_nc', default=5e-4, type=float,
                        help="weight of normal consistency loss (schedule start)")
    parser.add_argument('--weight_edge', default=5e-4, type=float,
                        help="weight of edge loss (schedule start)")
    parser.add_argument('--weight_shrink', default=5e-4, type=float,
                        help="weight for shrinking loss (schedule start)")
    parser.add_argument('--weight_kinetic', default=5e-3, type=float,
                        help="weight for the kinetic loss (schedule start)")
    parser.add_argument('--weight_shear', default=5.0e-6, type=float,
                        help="weight for the shear loss (schedule start)")

    # ------ Loss weight schedules: end values (also used directly when loading_pretrained=True) ------
    parser.add_argument('--lr_end', default=1e-6, type=float,
                        help="learning rate (schedule end / pretrained value)")
    parser.add_argument('--weight_lap_end', default=0.025, type=float,
                        help="weight_lap schedule end / pretrained value")
    parser.add_argument('--weight_edge_end', default=2.5e-5, type=float,
                        help="weight_edge schedule end / pretrained value")
    parser.add_argument('--weight_nc_end', default=2.5e-5, type=float,
                        help="weight_nc schedule end / pretrained value")
    parser.add_argument('--weight_shrink_end', default=2.5e-5, type=float,
                        help="weight_shrink schedule end / pretrained value")
    parser.add_argument('--weight_kinetic_end', default=5e-3, type=float,
                        help="weight for the kinetic loss (schedule end)")
    parser.add_argument('--weight_shear_end', default=5.0e-6, type=float,
                        help="weight for the shear loss (schedule end)")

    # ------ subplate-only override ------
    parser.add_argument('--subplate_artificial_shrink_epochs', default=21, type=int,
                        help="for subplate surfaces, train to artificially shrink up to this epoch")

    args = parser.parse_args()
    train_loop(args)

