#!/bin/bash

# ==============================================================================
# SCRIPT CONFIGURATION
# ==============================================================================
PYTHON_CODE="train-submarine-wkinetic-wshear.py"
# Path below expects header with:
# subject_id  scan_age  img_wm_path(path to registered T2w image))  subplate_L(pseudo-GT)  subplate_R(pseudo-GT)
TSV_PATH="/PATH/TO/TSV-FOLDERS/"  # e.g.: train.tsv / valid.tsv / test.tsv
DATA_TYPE="dhcp"
EXP_TAG="Submarine-wKinetic-wShear"
DEVICE="cuda:0"
N_EPOCHS=300

################# THE EXPERIMENTS:
MODEL_PATH=(
    "./models-Submarine-wKinetic-const-5.0e-3-wShear-const-5.0e-6/"
)

################# THE PREDICTIONS DURING TRAINING
INTERMEDIATE_FOLDER=(
    "./predictions_during_training/submarine_wkinetic_const-5.0e-4_wshear_const-5.0e-6_MB/"
)

# Architecture Parameters
STEP_SIZE=0.02
N_SVF=4
N_RES=3

# Pretrained Control (Set to "true" to append --loading_pretrained flag)
LOADING_PRETRAINED=false

# Schedule Start Values
LR=5e-5
WEIGHT_LAP=0.5
WEIGHT_NC=5e-4
WEIGHT_EDGE=5e-4
WEIGHT_SHRINK=5e-4
WEIGHT_KINETIC=( "5.0e-3" )
WEIGHT_SHEAR=( "5.0e-6" )

# Schedule End / Pretrained Values
LR_END=1e-6
WEIGHT_LAP_END=0.025
WEIGHT_EDGE_END=2.5e-5
WEIGHT_NC_END=2.5e-5
WEIGHT_SHRINK_END=2.5e-5
WEIGHT_KINETIC_END=( "5.0e-3" )
WEIGHT_SHEAR_END=( "5.0e-6" )

# Subplate Schedule Controls
SUBPLATE_ARTIFICIAL_SHRINK_EPOCHS=0

# ==============================================================================
# EXECUTION LOOP
# ==============================================================================
# Loop through all experiment indices (0, 1, 2...)
for i in "${!MODEL_PATH[@]}"; do

    for surf_type in subplate ; do

        for surf_hemi in left ; do

                echo "----------------------------------------------------------------------"
                echo "Running Experiment $((i+1))/${#MODEL_PATH[@]} | ${surf_hemi} ${surf_type} | ${PYTHON_CODE} | ${EXP_TAG}"
                echo "----------------------------------------------------------------------"

                # Build optional flag for pretrained checkpointing
                EXTRA_FLAGS=""
                if [ "$LOADING_PRETRAINED" = true ]; then
                    EXTRA_FLAGS="--loading_pretrained"
                fi

                echo -e "${MODEL_PATH[i]}" "${WEIGHT_KINETIC[i]}" "${WEIGHT_SHEAR[i]}"
                echo -e "${INTERMEDIATE_FOLDER[i]}"

                python ${PYTHON_CODE} \
                    --tsv_path="${TSV_PATH}" \
                    --model_path="${MODEL_PATH[i]}" \
                    --data_name="${DATA_TYPE}" \
                    --surf_type="${surf_type}" \
                    --surf_hemi="${surf_hemi}" \
                    --device="${DEVICE}" \
                    --tag="${EXP_TAG}" \
                    --n_epoch=${N_EPOCHS} \
                    --step_size=${STEP_SIZE} \
                    --n_svf=${N_SVF} \
                    --n_res=${N_RES} \
                    --lr=${LR} \
                    --weight_lap=${WEIGHT_LAP} \
                    --weight_nc=${WEIGHT_NC} \
                    --weight_edge=${WEIGHT_EDGE} \
                    --weight_shrink=${WEIGHT_SHRINK} \
                    --weight_kinetic="${WEIGHT_KINETIC[i]}" \
                    --weight_shear="${WEIGHT_SHEAR[i]}" \
                    --lr_end=${LR_END} \
                    --weight_lap_end=${WEIGHT_LAP_END} \
                    --weight_edge_end=${WEIGHT_EDGE_END} \
                    --weight_nc_end=${WEIGHT_NC_END} \
                    --weight_shrink_end=${WEIGHT_SHRINK_END} \
                    --weight_kinetic_end="${WEIGHT_KINETIC_END[i]}" \
                    --weight_shear_end="${WEIGHT_SHEAR_END[i]}" \
                    --subplate_artificial_shrink_epochs=${SUBPLATE_ARTIFICIAL_SHRINK_EPOCHS} \
                    --intermediate_folder="${INTERMEDIATE_FOLDER[i]}" \
                    ${EXTRA_FLAGS}

                sleep 4
                echo -e "\n\n"

        done   # left / right
    done    # surf_type
done   # experiments