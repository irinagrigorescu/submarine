#!/bin/bash

# Hemisphere ("left" or "right")
HEMI="left"

# Input and output paths (update these to match your directory structure)
FOLDER_IN_SURF="/path/to/your/input_surfaces"     # surfaces you want diffusion to be projected on (here, its midthickness)
FOLDER_IN_dMRI="/path/to/your/diffusion_data"     # where your diffusion data resides
FOLDER_OUT_SURF="/path/to/your/output_surfaces"   # where you want your outputs
TSV_FILE="/path/to/your/participants.tsv"         # file with participants

# Optional: Set to "/path/to/your/input_rois" to constrain smoothing within a cortical mask,
# or leave empty ("") to smooth across the entire surface
FOLDER_IN_ROI="/path/to/your/input_rois"          # for example, the mask could be the entire hemisphere without the medial wall

# Logs for your sanity
SUCCESS_LOG="${FOLDER_OUT_SURF}/surface-metrics-mapped-success.tsv"
FAILED_LOG="${FOLDER_OUT_SURF}/surface-metrics-mapped-failed.tsv"

# Creates output folder and populates success and failure logs
mkdir -p "${FOLDER_OUT_SURF}"
printf "participant_id\tsession_id\tscan_age\n" > "${SUCCESS_LOG}"
printf "participant_id\tsession_id\tscan_age\n" > "${FAILED_LOG}"

# Process TSV file line by line (expects columns: participant_id, session_id, scan_age)
{
    read -r header <&3

    while IFS=$'\t' read -u 3 -r pid sid scan_age _ || [ -n "$pid" ]; do
        pid=$(echo "$pid" | tr -d '\r')
        sid=$(echo "$sid" | tr -d '\r')
        scan_age=$(echo "$scan_age" | tr -d '\r')

        [ -z "$pid" ] && continue

        # build dhcp-type of subject_id
        SUBJ="sub-${pid}_ses-${sid}"
        subj_dmri_dir="${FOLDER_IN_dMRI}/${SUBJ}"
        subj_out_dir="${FOLDER_OUT_SURF}/${SUBJ}"

        echo "========================================"
        echo "Processing: ${SUBJ} (Scan Age: ${scan_age})"

        # Required inputs
        surf_mid="${FOLDER_IN_SURF}/${SUBJ}/${SUBJ}_pred_${HEMI}_midthickness.surf.gii"
        t2_vol="${FOLDER_IN_SURF}/${SUBJ}/${SUBJ}_T2w.nii.gz"
        mean_b0="${subj_dmri_dir}/${SUBJ}_mean_bzero.nii.gz"
        md_nii="${subj_dmri_dir}/${SUBJ}_tensor_MD.nii.gz"

        # Affine transform files
        xfm_t2w_to_dwi="${subj_dmri_dir}/${SUBJ}_from-T2w_to-dwi_mode-image.mat"
        xfm_dwi_to_t2w="${subj_dmri_dir}/${SUBJ}_from-dwi_to-T2w_mode-image.mat"

        # Generate T2w-to-dwi transform via inversion if missing
        if [ ! -f "${xfm_t2w_to_dwi}" ]; then
            if [ -f "${xfm_dwi_to_t2w}" ]; then
                echo "INFO: T2w-to-dwi transform missing. Inverting dwi-to-T2w matrix..."
                if ! convert_xfm -omat "${xfm_t2w_to_dwi}" -inverse "${xfm_dwi_to_t2w}"; then
                    echo "FAILED: Matrix inversion failed for ${SUBJ}"
                    printf "%s\t%s\t%s\n" "$pid" "$sid" "$scan_age" >> "${FAILED_LOG}"
                    continue
                fi
            else
                echo "FAILED: Neither T2w-to-dwi nor dwi-to-T2w transform found for ${SUBJ}"
                printf "%s\t%s\t%s\n" "$pid" "$sid" "$scan_age" >> "${FAILED_LOG}"
                continue
            fi
        fi

        # Verify all required files exist
        if [ ! -f "$surf_mid" ] || [ ! -f "$t2_vol" ] || [ ! -f "$xfm_t2w_to_dwi" ] || \
           [ ! -f "$mean_b0" ] || [ ! -f "$md_nii" ]; then
            echo "FAILED: Missing required input files for ${SUBJ}"
            printf "%s\t%s\t%s\n" "$pid" "$sid" "$scan_age" >> "${FAILED_LOG}"
            continue
        fi

        # Configure optional ROI argument for smoothing
        roi_args=()
        if [ -n "${FOLDER_IN_ROI}" ]; then
            roi_file="${FOLDER_IN_ROI}/${SUBJ}/${SUBJ}_pred_${HEMI}_roi.shape.gii"
            if [ ! -f "$roi_file" ]; then
                echo "FAILED: Missing specified ROI file (${roi_file}) for ${SUBJ}"
                printf "%s\t%s\t%s\n" "$pid" "$sid" "$scan_age" >> "${FAILED_LOG}"
                continue
            fi
            roi_args=(-roi "${roi_file}")
        fi

        mkdir -p "${subj_out_dir}"

        # Output file paths
        surf_mid_diff="${subj_out_dir}/${SUBJ}_pred_${HEMI}_midthickness_diffspace.surf.gii"
        md_raw="${subj_out_dir}/${SUBJ}_pred_${HEMI}_MD_raw_noribbon.shape.gii"
        md_smoothed="${subj_out_dir}/${SUBJ}_pred_${HEMI}_MD_smoothed_noribbon.shape.gii"

        # Run Connectome Workbench mapping pipeline
        (
            set -e

            # 1. Transform midthickness surface from T2w space to diffusion MRI space
            #    this is best practice as we do not want to mess with the diffusion data
            wb_command -surface-apply-affine \
                "${surf_mid}" \
                "${xfm_t2w_to_dwi}" \
                "${surf_mid_diff}" \
                -flirt "${t2_vol}" "${mean_b0}"

            # 2. Map MD volume onto the diffusion-space surface
            wb_command -volume-to-surface-mapping \
                "${md_nii}" \
                "${surf_mid_diff}" \
                "${md_raw}" \
                -trilinear

            # 3. Smooth mapped metric along the surface (1mm Gaussian sigma)
            wb_command -metric-smoothing \
                "${surf_mid_diff}" \
                "${md_raw}" \
                1 \
                "${md_smoothed}" "${roi_args[@]}"
        )

        # Verify execution and output
        if [ $? -eq 0 ] && [ -f "$md_smoothed" ]; then
            echo "SUCCESS: Created ${md_smoothed}"
            printf "%s\t%s\t%s\n" "$pid" "$sid" "$scan_age" >> "${SUCCESS_LOG}"
        else
            echo "FAILED: Processing error for ${SUBJ}"
            printf "%s\t%s\t%s\n" "$pid" "$sid" "$scan_age" >> "${FAILED_LOG}"
        fi

    done
} 3< "${TSV_FILE}"
