from pathlib import Path
from PIL import Image, ImageDraw


figure_root = Path(
    "/Users/shinsuke/Library/CloudStorage/Dropbox/p24_FoodMRI/"
    "fMRI_GLMs_MVPA/figures_MRIcroGL"
)

# Only the near-white region connected to the outer canvas is removed.
# This preserves white/gray intensities inside the outlined brain image.
input_files = sorted(figure_root.glob("*/X_*mm.png"))
num_written = 0
for input_file in input_files:
    if input_file.stem.endswith("_transparent"):
        continue
    image = Image.open(input_file).convert("RGBA")
    ImageDraw.floodfill(
        image,
        xy=(0, 0),
        value=(255, 255, 255, 0),
        thresh=8,
    )
    output_file = input_file.with_name(input_file.stem + "_transparent.png")
    image.save(output_file)
    print(output_file)
    num_written += 1

print("Created {} transparent PNG files".format(num_written))
