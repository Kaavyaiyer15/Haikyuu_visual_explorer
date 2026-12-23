
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# --------------------------------------------------
# Setup
# --------------------------------------------------

ASSETS = Path("assets")
ASSETS.mkdir(exist_ok=True)

metadata = pd.read_csv("metadata.csv")

# Load cached features
clip_data = np.load("cache/features/clip_vit_b32_features.npz")
rgb_data = np.load("cache/features/rgb_histograms_32.npz")

clip_features = clip_data["features"]
clip_paths = clip_data["paths"]

rgb_features = rgb_data["features"]
rgb_paths = rgb_data["paths"]

# Standardise path formatting for matching
def normalise_path(path):
    path = str(path).replace("\\", "/")
    return path.split("haikyuu_images/", 1)[-1]

metadata["normalised_path"] = metadata["file_path"].apply(normalise_path)

category_lookup = dict(
    zip(metadata["normalised_path"], metadata["category_id"].astype(str))
)

clip_categories = [
    category_lookup.get(normalise_path(path), "Unknown")
    for path in clip_paths
]

# --------------------------------------------------
# Graph 1: Dataset category distribution
# --------------------------------------------------

counts = metadata["category_id"].astype(str).value_counts()
counts = counts.sort_index(
    key=lambda index: index.map(lambda x: int(x))
)

plt.figure(figsize=(15, 6))
plt.bar(counts.index, counts.values)

plt.title("Distribution of Images Across Haikyuu Categories")
plt.xlabel("Category ID")
plt.ylabel("Number of Images")
plt.xticks(rotation=90)
plt.tight_layout()

plt.savefig(ASSETS / "category_distribution.png", dpi=300)
plt.close()


# --------------------------------------------------
# Graph 2 and 3: PCA of CLIP embeddings
# --------------------------------------------------

# Centre the feature matrix
X = clip_features.astype(np.float64)
X_centered = X - X.mean(axis=0)

# Singular Value Decomposition
U, singular_values, Vt = np.linalg.svd(
    X_centered, full_matrices=False
)

# Calculate explained variance
explained_variance = singular_values ** 2 / (len(X) - 1)
explained_variance_ratio = (
    explained_variance / explained_variance.sum()
)

cumulative_variance = np.cumsum(explained_variance_ratio)

# Project onto first two principal components
pca_2d = U[:, :2] * singular_values[:2]

# Get category IDs for the cached CLIP images
clip_categories = [
    category_lookup.get(normalise_path(path), "Unknown")
    for path in clip_paths
]

unique_categories = sorted(
    set(clip_categories),
    key=lambda x: int(x) if x.lstrip("-").isdigit() else float("inf")
)

category_codes = {
    category: i for i, category in enumerate(unique_categories)
}

colour_values = np.array([
    category_codes[category] for category in clip_categories
])

# PCA scatter plot

from collections import Counter

category_counts = Counter(clip_categories)

top_categories = {
    category
    for category, count in category_counts.most_common(10)
}

plot_categories = [
    category if category in top_categories else "Other"
    for category in clip_categories
]

unique_plot_categories = sorted(
    set(plot_categories),
    key=lambda x: (x == "Other", int(x) if x != "Other" else 0)
)

category_codes = {
    category: i
    for i, category in enumerate(unique_plot_categories)
}

plot_colours = [
    category_codes[category]
    for category in plot_categories
]

plt.figure(figsize=(12, 8))

scatter = plt.scatter(
    pca_2d[:, 0],
    pca_2d[:, 1],
    c=plot_colours,
    cmap="tab10",
    s=5,
    alpha=0.6
)

colorbar = plt.colorbar(
    scatter,
    ticks=range(len(unique_plot_categories))
)
colorbar.ax.set_yticklabels(unique_plot_categories)
colorbar.set_label("Category ID")

plt.title("PCA of CLIP Image Embeddings")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.tight_layout()
plt.savefig(ASSETS / "clip_pca.png", dpi=300)
plt.close()


# Cumulative explained variance
plt.figure(figsize=(9, 5))

plt.plot(
    range(1, len(cumulative_variance) + 1),
    cumulative_variance,
    marker="."
)

plt.title("Cumulative Explained Variance of CLIP Embeddings")
plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance")
plt.ylim(0, 1.05)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(ASSETS / "clip_explained_variance.png", dpi=300)
plt.close()


# --------------------------------------------------
# Graph 4: RGB vs CLIP similarity comparison
# --------------------------------------------------

# Find images present in both feature caches
rgb_index = {
    normalise_path(path): i
    for i, path in enumerate(rgb_paths)
}

common_paths = [
    normalise_path(path)
    for path in clip_paths
    if normalise_path(path) in rgb_index
]

if len(common_paths) < 2:
    raise ValueError(
        "Not enough matching images between the RGB and CLIP caches."
    )

# Use the same 30 images in both comparisons
sample_paths = common_paths[:30]

clip_indices = {
    normalise_path(path): i
    for i, path in enumerate(clip_paths)
}

clip_sample = np.array([
    clip_features[clip_indices[path]]
    for path in sample_paths
])

rgb_sample = np.array([
    rgb_features[rgb_index[path]]
    for path in sample_paths
])


def cosine_similarity_matrix(features):
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    normalised = features / np.maximum(norms, 1e-12)
    return normalised @ normalised.T


clip_similarity = cosine_similarity_matrix(clip_sample)
rgb_similarity = cosine_similarity_matrix(rgb_sample)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

im1 = axes[0].imshow(rgb_similarity, vmin=-1, vmax=1, cmap="viridis")
axes[0].set_title("RGB Histogram Similarity")
axes[0].set_xlabel("Image Index")
axes[0].set_ylabel("Image Index")

im2 = axes[1].imshow(clip_similarity, vmin=-1, vmax=1, cmap="viridis")
axes[1].set_title("CLIP Embedding Similarity")
axes[1].set_xlabel("Image Index")
axes[1].set_ylabel("Image Index")

fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

fig.suptitle("Comparison of RGB and CLIP Similarity")
plt.tight_layout()

plt.savefig(ASSETS / "rgb_vs_clip_similarity.png", dpi=300)
plt.close()

print("All graphs generated successfully.")

print(f"Total dataset images: {len(metadata)}")
print(f"CLIP images used for PCA: {len(clip_features)}")
print(f"Images shared by both caches: {len(common_paths)}")
print(
    f"Variance explained by first 2 PCs: "
    f"{cumulative_variance[1] * 100:.2f}%"
)
print(f"Graphs saved in: {ASSETS.resolve()}")
