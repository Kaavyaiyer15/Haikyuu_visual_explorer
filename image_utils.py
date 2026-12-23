
from pathlib import Path
from PIL import Image, ImageOps

IMAGE_DIR = Path("haikyuu_images")
THUMBNAIL_DIR = Path("cache/thumbnails")

SUPPORTED_FORMATS = {".png", ".jpg", ".jpeg", ".webp"}


def discover_images(image_root=IMAGE_DIR):
    """Find images recursively and retain their category IDs."""
    items = []

    for category_dir in sorted(image_root.iterdir()):
        if not category_dir.is_dir():
            continue

        for path in sorted(category_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in SUPPORTED_FORMATS:
                items.append({
                    "path": str(path),
                    "category": category_dir.name,
                    "filename": path.name
                })

    return items


def make_thumbnail(image_path, size=64):
    """Create a square thumbnail while preserving the original aspect ratio."""
    path = Path(image_path)
    THUMBNAIL_DIR.mkdir(parents=True, exist_ok=True)

    stat = path.stat()
    cache_name = f"{path.stem}_{size}_{stat.st_size}_{stat.st_mtime_ns}.jpg"
    target = THUMBNAIL_DIR / cache_name

    if target.exists():
        try:
            with Image.open(target) as cached:
                return cached.convert("RGB").copy()
        except Exception:
            target.unlink(missing_ok=True)

    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((size, size), Image.Resampling.LANCZOS)

        thumbnail = Image.new("RGB", (size, size), "white")
        x = (size - image.width) // 2
        y = (size - image.height) // 2
        thumbnail.paste(image, (x, y))

        thumbnail.save(target, "JPEG", quality=88, optimize=True)

    return thumbnail
