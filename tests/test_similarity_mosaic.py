from mosaic import create_mosaic
from image_utils import discover_images

items = discover_images()[:500]

create_mosaic(
    items,
    output_path="outputs/similarity_mosaic.jpg",
    columns=25,
    thumb_size=128,
    max_images=500,
    ordering="similarity",
    pattern="raster"
)