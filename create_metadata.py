
from pathlib import Path
import csv

# Main image directory
IMAGE_DIR = Path("haikyuu_images")

# Output CSV
OUTPUT_FILE = Path("metadata.csv")

# Supported image formats
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

rows = []

# Go through every category folder
for category_folder in sorted(IMAGE_DIR.iterdir()):
    if not category_folder.is_dir():
        continue

    category_id = category_folder.name

    # Find images inside this category
    for image_path in sorted(category_folder.iterdir()):
        if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:

            rows.append({
                "image_id": f"img_{len(rows) + 1:05d}",
                "file_path": image_path.as_posix(),
                "category_id": category_id
            })

# Write metadata to CSV
with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["image_id", "file_path", "category_id"]
    )
    writer.writeheader()
    writer.writerows(rows)

print(f"Metadata created successfully!")
print(f"Total images recorded: {len(rows)}")
print(f"CSV saved at: {OUTPUT_FILE.resolve()}")
