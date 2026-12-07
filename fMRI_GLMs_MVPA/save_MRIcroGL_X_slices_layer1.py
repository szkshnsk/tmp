import os
import gl

# MRIcroGL batch export for the positive RFX map of CLIP AllLayers layer 1
# (trunk_stem), thresholded at voxel-level FWE p < 0.05, k = 10.
project_dir = "/Users/shinsuke/Library/CloudStorage/Dropbox/p24_FoodMRI/fMRI_GLMs_MVPA"
overlay_file = os.path.join(
    project_dir,
    "glm_000_mvpa",
    "rsa_004_CLIP_AllLayers",
    "1",
    "spmT_0001_voxelFWE_p05_k10.nii",
)
output_dir = os.path.join(
    project_dir,
    "figures_MRIcroGL",
    "rsa_004_CLIP_AllLayers_layer01_trunk_stem",
)
os.makedirs(output_dir, exist_ok=True)

gl.resetdefaults()
gl.backcolor(255, 255, 255)
gl.loadimage("spm152")
gl.overlayload(overlay_file)
gl.colorname(1, "4hot")
gl.minmax(1, 0, 12)
gl.opacity(1, 100)
gl.colorbarposition(0)
gl.linewidth(0)
for x_mm in (-50, -30, -10, 10, 30, 50):
    gl.orthoviewmm(x_mm, 0, 0)
    # orthoviewmm switches to the three-plane MPR view, so select the
    # sagittal-only view after setting the coordinate.
    gl.view(4)
    output_file = os.path.join(output_dir, "X_{:+03d}mm.png".format(x_mm))
    gl.savebmp(output_file)
    print(output_file)
