
from image_utils import discover_images
from clip_similarity import (
    get_cached_clip_features,
    cosine_similarity_matrix
)

# Start with 100 images
items = discover_images()[:100]

print("Images selected:", len(items))

# Extract or load CLIP embeddings
features = get_cached_clip_features(items)

print("\nFeature matrix shape:", features.shape)

# Calculate pairwise similarity
similarity = cosine_similarity_matrix(features)

print("Similarity matrix shape:", similarity.shape)

print("\nSimilarity between first two images:",
      similarity[0, 1])

print("Minimum similarity:", similarity.min())
print("Maximum similarity:", similarity.max())

print("\nCLIP test completed!")
