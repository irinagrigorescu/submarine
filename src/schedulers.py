########################################################################
###### IRINA GRIGORESCU
######
###### Weight schedulers during training
########################################################################

def loss_weight_schedule(epoch,
                         w_start,
                         w_end,
                         total_epochs=600):
    """
    Linear decay schedule from w_start at epoch 0 down to w_end at total_epochs.
    Handles lr, w_lap, w_edge, w_nc, and w_inflate.

    Parameters
    ----------
    epoch : int
        Current training epoch.
    w_start : float
        Start weight
    w_end : float
        End weight to be reached
    total_epochs : int
        Number of epochs

    Returns
    -------
    w_ : float
        Scheduled loss weight.
    """

    if epoch >= total_epochs:
        return w_end

    t = epoch / total_epochs
    return w_start + (w_end - w_start) * t


def get_training_weights(epoch: int,
                         surf_type: str,
                         loading_pretrained: bool,
                         total_epochs: int = 600,
                         n_epochs_keep_weights: int = 20,
                         # lr schedule
                         lr_start: float = 0.00005,
                         lr_end: float = 0.000001,
                         # weight_lap schedule
                         w_lap_start: float = 0.5,
                         w_lap_end: float = 0.025,
                         # weight_edge schedule
                         w_edge_start: float = 0.0005,
                         w_edge_end: float = 0.000025,
                         # weight_nc schedule
                         w_nc_start: float = 0.0005,
                         w_nc_end: float = 0.000025,
                         # weight_shrink schedule
                         w_shrink_start: float = 0.0005,
                         w_shrink_end: float = 0.000025):
    """
    Returns all training weights, and learning rate for the epoch.

    Behavior
    --------
    - loading_pretrained=True:
        Same weights for both "pial" and "white" — equal to the fully-decayed
        ("_end") values of each schedule
    - loading_pretrained=False:
        lr / weight_lap / weight_edge / weight_nc / weight_inflate
        follow the same decay schedules for "pial" and "white".
    """

    # ---------------------------------------------------------
    # Pretrained model: always use the final values
    # ---------------------------------------------------------
    # These are just the fully-decayed ("_end") values of the schedules below,
    # so we reuse the same parameters instead of duplicating literals.
    if loading_pretrained:
        return {
            "lr": lr_end,
            "weight_lap": w_lap_end,
            "weight_edge": w_edge_end,
            "weight_nc": w_nc_end,
            "weight_shrink": w_shrink_end,
        }

    # ---------------- Decay schedules for training ----------------
    # Keep all values fixed during the initial holding period
    if epoch < n_epochs_keep_weights:
        lr = lr_start
        weight_lap = w_lap_start
        weight_edge = w_edge_start
        weight_nc = w_nc_start
        weight_shrink = w_shrink_start

    else:
        # Shift the scheduler so that:
        # epoch=n_epochs_keep_weights begins the decay
        # epoch=total_epochs reaches the final value
        schedule_epoch = epoch - n_epochs_keep_weights + 1
        schedule_total_epochs = total_epochs - n_epochs_keep_weights + 1

        lr = loss_weight_schedule(epoch=schedule_epoch, w_start=lr_start, w_end=lr_end,
                                  total_epochs=schedule_total_epochs)
        weight_lap = loss_weight_schedule(epoch=schedule_epoch, w_start=w_lap_start, w_end=w_lap_end,
                                          total_epochs=schedule_total_epochs)
        weight_edge = loss_weight_schedule(epoch=schedule_epoch, w_start=w_edge_start, w_end=w_edge_end,
                                           total_epochs=schedule_total_epochs)
        weight_nc = loss_weight_schedule(epoch=schedule_epoch, w_start=w_nc_start, w_end=w_nc_end,
                                         total_epochs=schedule_total_epochs)
        weight_shrink = loss_weight_schedule(epoch=schedule_epoch, w_start=w_shrink_start, w_end=w_shrink_end,
                                             total_epochs=schedule_total_epochs)

    return {
        "lr": lr,
        "weight_lap": weight_lap,
        "weight_edge": weight_edge,
        "weight_nc": weight_nc,
        "weight_shrink": weight_shrink,
    }


def get_training_weights_wkinetic_wshear(epoch: int,
                                            surf_type: str,
                                            loading_pretrained: bool,
                                            total_epochs: int = 600,
                                            n_epochs_keep_weights: int = 20,
                                            # lr schedule
                                            lr_start: float = 0.00005,
                                            lr_end: float = 0.000001,
                                            # weight_lap schedule
                                            w_lap_start: float = 0.5,
                                            w_lap_end: float = 0.025,
                                            # weight_edge schedule
                                            w_edge_start: float = 0.0005,
                                            w_edge_end: float = 0.000025,
                                            # weight_nc schedule
                                            w_nc_start: float = 0.0005,
                                            w_nc_end: float = 0.000025,
                                            # weight_shrink schedule
                                            w_shrink_start: float = 0.0005,
                                            w_shrink_end: float = 0.000025,
                                            # weight_kinetic schedule
                                            w_kinetic_start: float = 0.0005,
                                            w_kinetic_end: float = 0.000025,
                                            # weight_shear schedule
                                            w_shear_start: float = 0.0005,
                                            w_shear_end: float   = 0.000025):
    """
    Returns all training weights, and learning rate for the epoch.

    Behavior
    --------
    - loading_pretrained=True:
        Same weights for both "pial" and "white" — equal to the fully-decayed
        ("_end") values of each schedule
    - loading_pretrained=False:
        lr / weight_lap / weight_edge / weight_nc / weight_inflate
        follow the same decay schedules for "pial" and "white".
    """

    # Get base training weights from the original function
    current_weights = get_training_weights(
                            epoch=epoch,
                            surf_type=surf_type,
                            loading_pretrained=loading_pretrained,
                            total_epochs=total_epochs,
                            n_epochs_keep_weights=n_epochs_keep_weights,
                            lr_start=lr_start,
                            lr_end=lr_end,
                            w_lap_start=w_lap_start,
                            w_lap_end=w_lap_end,
                            w_edge_start=w_edge_start,
                            w_edge_end=w_edge_end,
                            w_nc_start=w_nc_start,
                            w_nc_end=w_nc_end,
                            w_shrink_start=w_shrink_start,
                            w_shrink_end=w_shrink_end,
    )

    # Determine weight_kinetic based on conditions
    if loading_pretrained:
        weight_kinetic = w_kinetic_end
        weight_shear = w_shear_end

        # Add weight_kinetic to dictionary and return
        current_weights["weight_kinetic"] = weight_kinetic
        current_weights["weight_shear"] = weight_shear
        return current_weights

    if epoch < n_epochs_keep_weights:
        weight_kinetic = w_kinetic_start
        weight_shear = w_shear_start
    else:
        schedule_epoch = epoch - n_epochs_keep_weights + 1
        schedule_total_epochs = total_epochs - n_epochs_keep_weights + 1

        weight_kinetic = loss_weight_schedule(
            epoch=schedule_epoch,
            w_start=w_kinetic_start,
            w_end=w_kinetic_end,
            total_epochs=schedule_total_epochs,
        )

        weight_shear = loss_weight_schedule(
            epoch=schedule_epoch,
            w_start=w_shear_start,
            w_end=w_shear_end,
            total_epochs=schedule_total_epochs,
        )

    # Add weight_kinetic to dictionary
    current_weights["weight_kinetic"] = weight_kinetic
    # Add weight_shear to dictionary
    current_weights["weight_shear"] = weight_shear
    return current_weights

