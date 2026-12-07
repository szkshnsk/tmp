"""Create full-resolution 5%-placement copies for RFX 004 PNGs.

Pixel dimensions and alpha transparency are retained. Setting the PNG
resolution to 1440 ppi makes Illustrator place it at 5% of the default
72-ppi size without resampling the image.
"""

from pathlib import Path

from PIL import Image


FIGURE_ROOT = Path(
    "/Users/shinsuke/Library/CloudStorage/Dropbox/p24_FoodMRI/"
    "fMRI_GLMs_MVPA/figures_MRIcroGL"
)
OUTPUT_FOLDERS = (
    "rsa_004_CLIP_AllLayers_layer01_trunk_stem",
    "rsa_004_CLIP_AllLayers_layer02_trunk_stages_0",
    "rsa_004_CLIP_AllLayers_layer03_trunk_stages_1",
    "rsa_004_CLIP_AllLayers_layer04_trunk_stages_2",
    "rsa_004_CLIP_AllLayers_layer05_trunk_stages_3",
    "rsa_004_CLIP_AllLayers_layer06_finalFeatures_norm",
)
PLACEMENT_SCALE = 0.05
OUTPUT_PPI = 72 / PLACEMENT_SCALE


num_written = 0
for folder_name in OUTPUT_FOLDERS:
    folder = FIGURE_ROOT / folder_name
    input_files = sorted(folder.glob("X_*mm_transparent_cropped.png"))
    if len(input_files) != 6:
        raise RuntimeError(
            "Expected 6 cropped PNG files in {}, found {}".format(
                folder, len(input_files)
            )
        )

    for input_file in input_files:
        with Image.open(input_file) as source:
            source = source.convert("RGBA")
            output_file = input_file.with_name(
                input_file.stem + "_5pct.png"
            )
            source.save(
                output_file,
                optimize=True,
                dpi=(OUTPUT_PPI, OUTPUT_PPI),
            )
            print(
                "{}: {} px retained; 5% placement at {:.0f} ppi".format(
                    output_file, source.size, OUTPUT_PPI
                )
            )
            num_written += 1

print("Created {} RFX 004 5%-placement PNG files".format(num_written))

