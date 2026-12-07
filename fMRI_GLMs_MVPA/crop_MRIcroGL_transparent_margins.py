from pathlib import Path
from PIL import Image


figure_root = Path(
    "/Users/shinsuke/Library/CloudStorage/Dropbox/p24_FoodMRI/"
    "fMRI_GLMs_MVPA/figures_MRIcroGL"
)

input_files = sorted(figure_root.glob("*/X_*mm_transparent.png"))
num_written = 0

for input_file in input_files:
    if input_file.stem.endswith("_cropped"):
        continue

    image = Image.open(input_file).convert("RGBA")
    opaque_bounds = image.getchannel("A").getbbox()
    if opaque_bounds is None:
        raise ValueError("Image has no visible pixels: {}".format(input_file))

    cropped = image.crop(opaque_bounds)
    output_file = input_file.with_name(input_file.stem + "_cropped.png")
    cropped.save(output_file)
    print("{}: {} -> {}".format(input_file.name, image.size, cropped.size))
    num_written += 1

print("Created {} tightly cropped transparent PNG files".format(num_written))
