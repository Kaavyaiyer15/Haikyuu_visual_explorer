
from mosaic import create_mosaic
from image_utils import discover_images

items = discover_images()

patterns = ["raster", "zigzag", "spiral", "hilbert"]

for pattern in patterns:
    create_mosaic(
        items,
        output_path=f"outputs/{pattern}_mosaic.jpg",
        columns=25,
        thumb_size=128,
        max_images=500,
        ordering="original",
        pattern=pattern
    )

print("All four mosaics generated!")
