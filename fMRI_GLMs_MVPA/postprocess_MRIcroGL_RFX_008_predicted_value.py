"""Create transparent, tightly cropped, full-resolution 6% placement PNGs."""

from pathlib import Path

from PIL import Image, ImageChops, ImageDraw


OUTPUT_DIR = Path(
    "/Users/shinsuke/Library/CloudStorage/Dropbox/p24_FoodMRI/"
    "fMRI_GLMs_MVPA/figures_MRIcroGL/"
    "rsa_008_CLIP_AllLayers_CLIPPredValue_"
    "regressor07_CLIP_predicted_subjective_value"
)
PLACEMENT_SCALE = 0.06
OUTPUT_PPI = 72 / PLACEMENT_SCALE

input_files = sorted(OUTPUT_DIR.glob("X_*mm.png"))
if len(input_files) != 6:
    raise FileNotFoundError(
        "Expected six raw MRIcroGL PNG files in {}, found {}".format(
            OUTPUT_DIR, len(input_files)
        )
    )

for input_file in input_files:
    background_file = input_file.with_name("_background_" + input_file.name)
    if not background_file.is_file():
        raise FileNotFoundError(
            "Missing matching background-only image: {}".format(
                background_file
            )
        )

    image = Image.open(input_file).convert("RGBA")
    background = Image.open(background_file).convert("RGB")
    if background.size != image.size:
        raise ValueError(
            "Image-size mismatch: {} versus {}".format(
                input_file, background_file
            )
        )

    # MRIcroGL's white canvas is outside the visible brain. Restore those
    # pixels from the background so thresholded voxels cannot appear in air.
    white = Image.new("RGB", background.size, (255, 255, 255))
    distance_from_white = ImageChops.difference(background, white).convert("L")
    brain_outline_mask = distance_from_white.point(
        lambda value: 255 if value > 5 else 0
    )
    clipped_rgb = Image.composite(
        image.convert("RGB"), background, brain_outline_mask
    )
    image = clipped_rgb.convert("RGBA")
    image.save(input_file)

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
        input_file.stem + "_transparent_cropped_6pct.png"
    )
    cropped.save(
        placement_file,
        optimize=True,
        dpi=(OUTPUT_PPI, OUTPUT_PPI),
    )
    print(
        "{}: raw {} px; cropped {} px; 6% placement copy at {:.0f} ppi".format(
            input_file.name, image.size, cropped.size, OUTPUT_PPI
        )
    )

    background_file.unlink()

print("Postprocessed six MRIcroGL slices in {}".format(OUTPUT_DIR))
