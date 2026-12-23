
from image_utils import discover_images
from similarity import (
    extract_features,
    cosine_similarity_matrix,
    greedy_similarity_order
)

# Use 500 images for initial testing
items = discover_images()[:500]

print("Images selected:", len(items))

# Extract colour histograms
features = extract_features(items)

print("\nFeature matrix shape:", features.shape)

# Calculate similarity
similarity = cosine_similarity_matrix(features)

print("Similarity matrix shape:", similarity.shape)

# Generate similarity-based ordering
order = greedy_similarity_order(similarity)

print("\nFirst 20 image indices:", order[:20])
print("Total images ordered:", len(order))

# Inspect similarity scores
print("\nSimilarity between first two images:",
      similarity[0, 1])
