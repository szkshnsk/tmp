import os
import gl


project_dir = "/Users/shinsuke/Library/CloudStorage/Dropbox/p24_FoodMRI/fMRI_GLMs_MVPA"
figure_root = os.path.join(project_dir, "figures_MRIcroGL")
x_coordinates_mm = (-50, -30, -10, 10, 30, 50)

# Explicit positive-effect list keeps the script compatible with the compact
# Python standard library bundled in MRIcroGL. Negative spmT_0002 maps are
# intentionally excluded.
positive_maps = [
    ("rsa_000_SV", 1, "regressor01_SV"),
    ("rsa_001_CLIP", 1, "regressor01_CLIP"),
    ("rsa_001_CONV", 1, "regressor01_CONV"),
    ("rsa_001_CLIP_partialCONV", 1, "regressor01_CLIP_partialCONV"),
    ("rsa_003_CLIP_LayerSV", 1, "regressor01_CLIP_trunk_stem"),
    ("rsa_003_CLIP_LayerSV", 2, "regressor02_CLIP_trunk_stages_2"),
    ("rsa_003_CLIP_LayerSV", 3, "regressor03_CLIP_finalFeatures_norm"),
    ("rsa_003_CLIP_LayerSV", 4, "regressor04_subjective_value"),
    ("rsa_004_CLIP_AllLayers", 1, "layer01_trunk_stem"),
    ("rsa_004_CLIP_AllLayers", 2, "layer02_trunk_stages_0"),
    ("rsa_004_CLIP_AllLayers", 3, "layer03_trunk_stages_1"),
    ("rsa_004_CLIP_AllLayers", 4, "layer04_trunk_stages_2"),
    ("rsa_004_CLIP_AllLayers", 5, "layer05_trunk_stages_3"),
    ("rsa_004_CLIP_AllLayers", 6, "layer06_finalFeatures_norm"),
]

gl.resetdefaults()
gl.backcolor(255, 255, 255)
gl.loadimage("spm152")
gl.colorbarposition(0)
gl.linewidth(0)

for analysis_name, model_index, folder_suffix in positive_maps:
    overlay_file = os.path.join(
        project_dir,
        "glm_000_mvpa",
        analysis_name,
        str(model_index),
        "spmT_0001_voxelFWE_p05_k10.nii",
    )
    if not os.path.isfile(overlay_file):
        raise FileNotFoundError(overlay_file)

    output_dir = os.path.join(
        figure_root, analysis_name + "_" + folder_suffix
    )
    os.makedirs(output_dir, exist_ok=True)

    gl.overlaycloseall()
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

print("Saved {} positive RFX maps x {} slices = {} PNG files".format(
    len(positive_maps), len(x_coordinates_mm),
    len(positive_maps) * len(x_coordinates_mm)
))
