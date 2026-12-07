"""Save positive, voxel-FWE-corrected RFX maps as MRIcroGL X slices.

Run this script from MRIcroGL's scripting window (Python), or pass it to
MRIcroGL with the ``-s`` command-line option.
"""

import os
import gl


PROJECT_DIR = "/Users/shinsuke/Library/CloudStorage/Dropbox/p24_FoodMRI/fMRI_GLMs_MVPA"
FIGURE_ROOT = os.path.join(PROJECT_DIR, "figures_MRIcroGL")
X_COORDINATES_MM = (-50, -30, -10, 10, 30, 50)

# spmT_0001 is the prespecified positive contrast. The corresponding negative
# contrasts have no surviving voxels and are intentionally not plotted.
POSITIVE_MAPS = [
    (
        "rsa_001_CONV_partialCLIP",
        1,
        "regressor01_CONV_partialCLIP",
    ),
    (
        "rsa_006_CLIP_CONV_GLM",
        1,
        "effect01_CLIP_unique",
    ),
    (
        "rsa_006_CLIP_CONV_GLM",
        2,
        "effect02_CONV_unique",
    ),
    (
        "rsa_006_CLIP_CONV_GLM",
        3,
        "effect03_CLIP_greater_than_CONV",
    ),
]


gl.resetdefaults()
gl.backcolor(255, 255, 255)
gl.loadimage("spm152")
gl.colorbarposition(0)
gl.linewidth(0)

for analysis_name, model_index, folder_suffix in POSITIVE_MAPS:
    overlay_file = os.path.join(
        PROJECT_DIR,
        "glm_000_mvpa",
        analysis_name,
        str(model_index),
        "spmT_0001_voxelFWE_p05_k10.nii",
    )
    if not os.path.isfile(overlay_file):
        raise FileNotFoundError(overlay_file)

    output_dir = os.path.join(
        FIGURE_ROOT,
        analysis_name + "_" + folder_suffix,
    )
    os.makedirs(output_dir, exist_ok=True)

    gl.overlaycloseall()
    gl.overlayload(overlay_file)
    gl.colorname(1, "4hot")
    gl.minmax(1, 0, 12)
    gl.opacity(1, 100)

    for x_mm in X_COORDINATES_MM:
        gl.orthoviewmm(x_mm, 0, 0)
        gl.view(4)
        output_file = os.path.join(
            output_dir,
            "X_{:+03d}mm.png".format(x_mm),
        )
        gl.savebmp(output_file)
        print(output_file)

print(
    "Saved {} positive RFX maps x {} slices = {} PNG files".format(
        len(POSITIVE_MAPS),
        len(X_COORDINATES_MM),
        len(POSITIVE_MAPS) * len(X_COORDINATES_MM),
    )
)
