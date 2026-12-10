########################################################################
###### Augmentations
########################################################################

import torch
import numpy as np

############################## oversample older subjects
def oversample_factor(age):
    if age >= 37.5:
        return 10  ## makes 20 subjects
    elif age >= 35.5:
        return 3  ## makes 21 subjects
    elif age >= 32.5:
        return 2  ## makes 16-18 subjects per age group
    else:
        return 1


###########################################################################
# AUGMENTATIONS
###########################################################################
from monai.transforms import (
    Compose, ScaleIntensityd, EnsureChannelFirstd,
    RandBiasFieldd, RandAdjustContrastd, RandGaussianNoised, RandGaussianSmoothd,
    ToTensord, RandHistogramShiftd, Affine,
)

#### all transforms
train_transforms_all_dhcp = Compose([
    EnsureChannelFirstd(keys=["image"], channel_dim="no_channel"),

    # ScaleIntensityRanged(keys=["image"], a_min=0, a_max=9000, b_min=0, b_max=1),
    ScaleIntensityd(keys=["image"], minv=0, maxv=1),

    # --- AUGMENTATIONS
    RandBiasFieldd(
        keys=["image"],
        coeff_range=(-0.5, 0.5),  # bias field strength
        degree=3,
        prob=0.7
    ),
    ScaleIntensityd(keys=["image"], minv=0, maxv=1),

    RandGaussianNoised(
        keys=["image"],
        std=0.02,
        prob=0.7
    ),
    RandGaussianSmoothd(
        keys=["image"],
        sigma_x=(0.5, 1.5),
        sigma_y=(0.5, 1.5),
        sigma_z=(0.5, 1.5),
        prob=0.7
    ),
    RandAdjustContrastd(
        keys=["image"],
        gamma=(.75, 1.25),
        invert_image=True,
        prob=0.7
    ),
    RandHistogramShiftd(
        keys=["image"],
        num_control_points=(3, 5),
        prob=0.7
    ),
    ScaleIntensityd(keys=["image"], minv=0, maxv=1),
    # --- end ---
    ToTensord(keys=["image"]),
])

#### no histogram shift
train_transforms_noHS_dhcp = Compose([
    EnsureChannelFirstd(keys=["image"], channel_dim="no_channel"),

    # ScaleIntensityRanged(keys=["image"], a_min=0, a_max=9000, b_min=0, b_max=1),
    ScaleIntensityd(keys=["image"], minv=0, maxv=1),

    # --- AUGMENTATIONS
    RandBiasFieldd(
        keys=["image"],
        coeff_range=(-0.5, 0.5),  # bias field strength
        degree=3,
        prob=0.7
    ),
    ScaleIntensityd(keys=["image"], minv=0, maxv=1),
    RandGaussianNoised(
        keys=["image"],
        std=0.02,
        prob=0.7
    ),
    RandGaussianSmoothd(
        keys=["image"],
        sigma_x=(0.5, 1.5),
        sigma_y=(0.5, 1.5),
        sigma_z=(0.5, 1.5),
        prob=0.7
    ),
    RandAdjustContrastd(
        keys=["image"],
        gamma=(.75, 1.25),
        invert_image=True,
        prob=0.7
    ),
    ScaleIntensityd(keys=["image"], minv=0, maxv=1),

    # --- end ---
    ToTensord(keys=["image"]),
])

#### only bias field and contrast and gaussian smoothing
train_transforms_BCS_dhcp = Compose([
    EnsureChannelFirstd(keys=["image"], channel_dim="no_channel"),

    # ScaleIntensityRanged(keys=["image"], a_min=0, a_max=9000, b_min=0, b_max=1),
    ScaleIntensityd(keys=["image"], minv=0, maxv=1),

    # --- AUGMENTATIONS
    RandBiasFieldd(
        keys=["image"],
        coeff_range=(-0.5, 0.5),  # bias field strength
        degree=3,
        prob=0.7
    ),
    ScaleIntensityd(keys=["image"], minv=0, maxv=1),
    RandGaussianSmoothd(
        keys=["image"],
        sigma_x=(0.5, 1.5),
        sigma_y=(0.5, 1.5),
        sigma_z=(0.5, 1.5),
        prob=0.7
    ),
    RandAdjustContrastd(
        keys=["image"],
        gamma=(.75, 1.25),
        invert_image=True,
        prob=0.7
    ),
    ScaleIntensityd(keys=["image"], minv=0, maxv=1),
    # --- end ---
    ToTensord(keys=["image"]),
])

#### validation or basically do nothing transforms
validation_transforms_dhcp = Compose([
    EnsureChannelFirstd(keys=["image"], channel_dim="no_channel"),

    # ScaleIntensityRanged(keys=["image"], a_min=0, a_max=9000, b_min=0, b_max=1),
    ScaleIntensityd(keys=["image"], minv=0.0, maxv=1.0),

    # --- end ---
    ToTensord(keys=["image"]),
])

#### apply random transforms
def apply_image_transform(vol_in_, device):
    """
    Apply a random MONAI-based augmentation to the input volume.
    Returns the augmented tensor on the specified device.
    """
    dict_for_aug = {"image": vol_in_[0]}
    choice = np.random.rand()

    if choice < 0.05:  # do nothing
        vol_aug = validation_transforms_dhcp(dict_for_aug)
    elif choice < 0.15: # do all: MONAI bias + MONAI noise + MONAI smooth + MONAI contrast + MONAI HS
        vol_aug = train_transforms_all_dhcp(dict_for_aug)
    elif choice < 0.5:  # do MONAI bias + MONAI smooth + MONAI contrast
        vol_aug = train_transforms_BCS_dhcp(dict_for_aug)
    else:  # do all but no histogram shift: MONAI bias + MONAI noise + MONAI smooth + MONAI contrast
        vol_aug = train_transforms_noHS_dhcp(dict_for_aug)

    return vol_aug["image"][None].to(device).float()


###########################################################################
# AUGMENTATIONS
###########################################################################
def random_rotation_matrix(max_deg=3.0, device='cpu', is_X_only=True, dtype=torch.float32):
    """
    Create a random 3x3 rotation
    Rotation: Euler angles ~ U(-max_deg, +max_deg)
    """
    # sample angles in radians
    angles = (torch.rand(3, device=device, dtype=dtype) * 2 - 1) * (max_deg * np.pi / 180.0)
    if is_X_only:
        ax, ay, az = angles[0], torch.tensor(0.0), torch.tensor(0.0)
    else:
        ax, ay, az = angles[0], angles[1], angles[2]

    Rx = torch.tensor([[1, 0, 0],
                       [0, torch.cos(ax), -torch.sin(ax)],
                       [0, torch.sin(ax), torch.cos(ax)]],
                      device=device, dtype=dtype)

    Ry = torch.tensor([[torch.cos(ay), 0, torch.sin(ay)],
                       [0, 1, 0],
                       [-torch.sin(ay), 0, torch.cos(ay)]],
                      device=device, dtype=dtype)

    Rz = torch.tensor([[torch.cos(az), -torch.sin(az), 0],
                       [torch.sin(az), torch.cos(az), 0],
                       [0, 0, 1]],
                      device=device, dtype=dtype)

    R = Rz @ Ry @ Rx

    return R  # shape (3,3)


def apply_rigid_transform(vol_in_, v_in_, v_gt, device, max_deg=5.0, prob=0.7):
    """
    Apply a random rigid rotation to the subject volume and vertices.

    Args:
        vol_in_ (torch.Tensor): Input volume, shape (C, H, W, D)
        v_in_ (torch.Tensor): Subject WM vertices, shape (N, 3)
        v_gt (torch.Tensor): Subject vertices, shape (N, 3)
        device (torch.device): Device
        max_deg (float): Maximum rotation in degrees
        prob (float): Probability of applying rotation

    Returns:
        vol_in_ (torch.Tensor): Rotated volume
        v_gt (torch.Tensor): Rotated vertices
    """
    if np.random.rand() < prob:
        # Generate random rotation matrix
        RotMAT = random_rotation_matrix(max_deg=max_deg, is_X_only=True, device=device)  # (3,3)

        # Apply rotation to vertices
        v_gt = v_gt @ RotMAT.T
        v_in_ = v_in_ @ RotMAT.T

        # Apply rotation to volume via affine
        vol_affine = torch.eye(4, device=device)
        vol_affine[:3, :3] = RotMAT

        # Affine transform expects inverse of the transformation
        vol_in_ = Affine(affine=torch.linalg.inv(vol_affine),
                         mode="nearest",
                         padding_mode="border")(vol_in_)[0].to(device).float()
    else:
        # No rotation applied
        vol_in_ = vol_in_.to(device).float()

    return vol_in_, v_in_, v_gt

