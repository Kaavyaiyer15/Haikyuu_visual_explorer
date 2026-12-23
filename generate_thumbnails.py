
from image_utils import discover_images, make_thumbnail

items = discover_images()
total = len(items)

print(f"Generating thumbnails for {total} images...")

for i, item in enumerate(items, start=1):
    try:
        make_thumbnail(item["path"], size=128)
    except Exception as e:
        print(f"Error processing {item['path']}: {e}")

    if i % 500 == 0 or i == total:
        print(f"Processed {i}/{total}")

print("Thumbnail generation complete!")
