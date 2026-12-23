
from pathlib import Path
from PIL import Image
from collections import Counter

IMAGE_DIR = Path("haikyuu_images")

dimensions = Counter()
formats = Counter()
unreadable = []

for path in IMAGE_DIR.rglob("*"):
    if not path.is_file():
        continue

    try:
        with Image.open(path) as img:
            dimensions[img.size] += 1
            formats[img.format] += 1
    except Exception as e:
        unreadable.append((str(path), str(e)))

print("Most common dimensions:")
for size, count in dimensions.most_common(15):
    print(size, ":", count)

print("\nImage formats:")
print(formats)

print("\nUnreadable images:", len(unreadable))
