"""Set MRIcroGL PNG placement size to 6% without resampling pixels.

The source PNGs have no explicit resolution metadata, so Adobe Illustrator treats
them as 72 ppi.  Setting the copies to 1200 ppi (= 72 / 0.06) makes their placed
width and height 6% of the originals while retaining every source pixel.
"""

from pathlib import Path

from PIL import Image


FIGURE_ROOT = Path(
    "/Users/shinsuke/Library/CloudStorage/Dropbox/p24_FoodMRI/"
    "fMRI_GLMs_MVPA/figures_MRIcroGL"
)
PLACEMENT_SCALE = 0.06
ILLUSTRATOR_DEFAULT_PPI = 72
OUTPUT_PPI = ILLUSTRATOR_DEFAULT_PPI / PLACEMENT_SCALE


input_files = sorted(FIGURE_ROOT.glob("*/X_*mm_transparent_cropped.png"))
if not input_files:
    raise FileNotFoundError("No tightly cropped MRIcroGL PNG files were found")

for input_file in input_files:
    with Image.open(input_file) as source:
        source = source.convert("RGBA")
        output_file = input_file.with_name(input_file.stem + "_6pct.png")
        source.save(output_file, optimize=True, dpi=(OUTPUT_PPI, OUTPUT_PPI))

        print(
            f"{input_file.name}: {source.size} px retained; "
            f"placement scale {PLACEMENT_SCALE:.0%}; {OUTPUT_PPI:.0f} ppi"
        )

print(
    f"Created {len(input_files)} full-resolution PNG files at "
    f"{PLACEMENT_SCALE:.0%} placement scale"
)
