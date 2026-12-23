
from image_utils import discover_images
from clip_similarity import get_cached_clip_features

items = discover_images()

print(f"Total images: {len(items)}")
print("Building full CLIP feature cache...")

features = get_cached_clip_features(items)

print("\nCLIP feature extraction complete!")
print(f"Feature matrix shape: {features.shape}")
