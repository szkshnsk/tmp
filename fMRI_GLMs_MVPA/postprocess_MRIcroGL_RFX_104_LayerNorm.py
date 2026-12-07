"""Create transparent, cropped, full-resolution 5%-placement PNGs."""

from pathlib import Path

from PIL import Image, ImageDraw


FIGURE_ROOT = Path(
    "/Users/shinsuke/Library/CloudStorage/Dropbox/p24_FoodMRI/"
    "fMRI_GLMs_MVPA/figures_MRIcroGL"
)
OUTPUT_FOLDERS = (
    "rsa_104_CLIP_AllLayers_LayerNorm_layer01_trunk_stem",
    "rsa_104_CLIP_AllLayers_LayerNorm_layer02_trunk_stages_0",
    "rsa_104_CLIP_AllLayers_LayerNorm_layer03_trunk_stages_1",
    "rsa_104_CLIP_AllLayers_LayerNorm_layer04_trunk_stages_2",
    "rsa_104_CLIP_AllLayers_LayerNorm_layer05_trunk_stages_3",
    "rsa_104_CLIP_AllLayers_LayerNorm_layer06_finalFeatures_norm",
)
PLACEMENT_SCALE = 0.05
OUTPUT_PPI = 72 / PLACEMENT_SCALE


def make_derivatives(input_file):
    image = Image.open(input_file).convert("RGBA")
    ImageDraw.floodfill(
        image,
        xy=(0, 0),
        value=(255, 255, 255, 0),
        thresh=8,
    )
    transparent_file = input_file.with_name(
        input_file.stem + "_transparent.png"
    )
    image.save(transparent_file)

    opaque_bounds = image.getchannel("A").getbbox()
    if opaque_bounds is None:
        raise ValueError("Image has no visible pixels: {}".format(input_file))
    cropped = image.crop(opaque_bounds)
    cropped_file = input_file.with_name(
        input_file.stem + "_transparent_cropped.png"
    )
    cropped.save(cropped_file)

    placement_file = input_file.with_name(
        input_file.stem + "_transparent_cropped_5pct.png"
    )
    cropped.save(
        placement_file,
        optimize=True,
        dpi=(OUTPUT_PPI, OUTPUT_PPI),
    )
    print(
        "{}: raw {} px; cropped {} px; 5% copy at {:.0f} ppi".format(
            input_file.name, image.size, cropped.size, OUTPUT_PPI
        )
    )


num_written = 0
for folder_name in OUTPUT_FOLDERS:
    folder = FIGURE_ROOT / folder_name
    input_files = sorted(folder.glob("X_*mm.png"))
    input_files = [
        path for path in input_files if "_transparent" not in path.stem
    ]
    if len(input_files) != 6:
        raise RuntimeError(
            "Expected 6 raw PNG files in {}, found {}".format(
                folder, len(input_files)
            )
        )
    for input_file in input_files:
        make_derivatives(input_file)
        num_written += 1

print("Postprocessed {} LayerNorm RFX PNG files".format(num_written))

