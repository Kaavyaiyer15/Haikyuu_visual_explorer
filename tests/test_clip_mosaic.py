from mosaic import create_mosaic
from image_utils import discover_images

items = discover_images()[:100]

create_mosaic(
    items,
    output_path="outputs/clip_mosaic.jpg",
    columns=10,
    thumb_size=128,
    max_images=100,
    ordering="clip",
    pattern="raster"
)