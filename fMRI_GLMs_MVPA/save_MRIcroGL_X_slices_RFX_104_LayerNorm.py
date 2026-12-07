"""Save positive RFX maps for six LayerNorm CLIP layers as X slices.

Run from MRIcroGL's scripting window, or pass this file to MRIcroGL with
the ``-s`` command-line option. Only positive voxel-FWE-corrected maps are
shown because no negative contrast contains surviving voxels.
"""

import os
import gl


PROJECT_DIR = (
    "/Users/shinsuke/Library/CloudStorage/Dropbox/p24_FoodMRI/"
    "fMRI_GLMs_MVPA"
)
FIGURE_ROOT = os.path.join(PROJECT_DIR, "figures_MRIcroGL")
X_COORDINATES_MM = (-50, -30, -10, 10, 30, 50)
LAYERS = (
    (1, "trunk_stem"),
    (2, "trunk_stages_0"),
    (3, "trunk_stages_1"),
    (4, "trunk_stages_2"),
    (5, "trunk_stages_3"),
    (6, "finalFeatures_norm"),
)

gl.resetdefaults()
gl.backcolor(255, 255, 255)
gl.loadimage("spm152")
gl.colorbarposition(0)
gl.linewidth(0)

for layer_index, layer_name in LAYERS:
    overlay_file = os.path.join(
        PROJECT_DIR,
        "glm_000_mvpa",
        "rsa_104_CLIP_AllLayers_LayerNorm",
        str(layer_index),
        "spmT_0001_voxelFWE_p05_k10.nii",
    )
    if not os.path.isfile(overlay_file):
        raise FileNotFoundError(overlay_file)

    output_dir = os.path.join(
        FIGURE_ROOT,
        "rsa_104_CLIP_AllLayers_LayerNorm_layer{:02d}_{}".format(
            layer_index, layer_name
        ),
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
            output_dir, "X_{:+03d}mm.png".format(x_mm)
        )
        gl.savebmp(output_file)
        print(output_file)

print(
    "Saved {} positive RFX maps x {} slices = {} PNG files".format(
        len(LAYERS),
        len(X_COORDINATES_MM),
        len(LAYERS) * len(X_COORDINATES_MM),
    )
)

