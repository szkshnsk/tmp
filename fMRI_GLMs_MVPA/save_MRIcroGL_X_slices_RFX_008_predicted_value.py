import os
import gl


project_dir = "/Users/shinsuke/Library/CloudStorage/Dropbox/p24_FoodMRI/fMRI_GLMs_MVPA"
overlay_file = os.path.join(
    project_dir,
    "glm_000_mvpa",
    "rsa_008_CLIP_AllLayers_CLIPPredValue",
    "7",
    "spmT_0001_voxelFWE_p05_k10.nii",
)
output_dir = os.path.join(
    project_dir,
    "figures_MRIcroGL",
    "rsa_008_CLIP_AllLayers_CLIPPredValue_"
    "regressor07_CLIP_predicted_subjective_value",
)
x_coordinates_mm = (-50, -30, -10, 10, 30, 50)

if not os.path.isfile(overlay_file):
    raise FileNotFoundError(overlay_file)
os.makedirs(output_dir, exist_ok=True)

gl.resetdefaults()
gl.backcolor(255, 255, 255)
gl.loadimage("spm152")
gl.colorbarposition(0)
gl.linewidth(0)

# Save matching background-only slices. The postprocessing script uses these
# images to remove overlay pixels that fall outside the visible brain outline.
for x_mm in x_coordinates_mm:
    gl.orthoviewmm(x_mm, 0, 0)
    gl.view(4)
    background_file = os.path.join(
        output_dir, "_background_X_{:+03d}mm.png".format(x_mm)
    )
    gl.savebmp(background_file)

gl.overlayload(overlay_file)
gl.colorname(1, "4hot")
gl.minmax(1, 0, 12)
gl.opacity(1, 100)

for x_mm in x_coordinates_mm:
    gl.orthoviewmm(x_mm, 0, 0)
    gl.view(4)
    output_file = os.path.join(
        output_dir, "X_{:+03d}mm.png".format(x_mm)
    )
    gl.savebmp(output_file)
    print(output_file)

print("Saved {} MRIcroGL sagittal slices".format(len(x_coordinates_mm)))
