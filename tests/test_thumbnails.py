
from image_utils import discover_images, make_thumbnail

items = discover_images()

print("Images discovered:", len(items))

for item in items[:5]:
    thumbnail = make_thumbnail(item["path"], size=128)
    print(
        item["filename"],
        "| Category:", item["category"],
        "| Thumbnail size:", thumbnail.size
    )

print("Thumbnail test completed!")
