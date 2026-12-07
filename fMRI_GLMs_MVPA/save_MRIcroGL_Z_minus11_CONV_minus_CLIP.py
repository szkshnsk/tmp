"""Save the positive ConvNeXt-minus-CLIP RFX contrast at MNI z = -11 mm."""

import os
import gl


PROJECT_DIR = (
    "/Users/shinsuke/Library/CloudStorage/Dropbox/p24_FoodMRI/"
    "fMRI_GLMs_MVPA"
)
OVERLAY_FILE = os.path.join(
    PROJECT_DIR,
    "glm_000_mvpa",
    "rsa_006_CLIP_CONV_GLM",
    "3",
    "spmT_0002_voxelFWE_p05_k10.nii",
)
OUTPUT_DIR = os.path.join(
    PROJECT_DIR,
    "figures_MRIcroGL",
    "rsa_006_CLIP_CONV_GLM_effect03_CONV_greater_than_CLIP",
)
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "Z_-11mm.png")

if not os.path.isfile(OVERLAY_FILE):
    raise FileNotFoundError(OVERLAY_FILE)
os.makedirs(OUTPUT_DIR, exist_ok=True)

gl.resetdefaults()
gl.backcolor(255, 255, 255)
gl.loadimage("spm152")
gl.colorbarposition(0)
gl.linewidth(0)
gl.overlayload(OVERLAY_FILE)
gl.colorname(1, "4hot")
gl.minmax(1, 0, 12)
gl.opacity(1, 100)
gl.orthoviewmm(0, 0, -11)
gl.view(1)
gl.savebmp(OUTPUT_FILE)

print(OUTPUT_FILE)

