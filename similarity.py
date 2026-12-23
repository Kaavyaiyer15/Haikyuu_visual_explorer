
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


CACHE_DIR = Path("cache/features")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def extract_histogram(image_path, bins=32):
    """Extract a normalized RGB colour histogram."""

    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img = img.resize((256, 256))
        pixels = np.asarray(img)

    features = []

    for channel in range(3):
        histogram, _ = np.histogram(
            pixels[:, :, channel],
            bins=bins,
            range=(0, 256)
        )
        features.extend(histogram)

    features = np.array(features, dtype=np.float32)
    features /= max(np.linalg.norm(features), 1e-12)

    return features


def extract_features(items, bins=32):
    """Extract colour features for a collection of images."""

    if not items:
        return np.empty((0, bins * 3), dtype=np.float32)

    all_features = []

    for i, item in enumerate(items, start=1):
        all_features.append(extract_histogram(item["path"], bins))

        if i % 100 == 0 or i == len(items):
            print(f"Extracted features: {i}/{len(items)}")

    return np.vstack(all_features)


def get_cached_features(items, bins=32):
    """Load cached features or extract and save them."""

    cache_file = CACHE_DIR / f"rgb_histograms_{bins}.npz"

    paths = [
        str(Path(item["path"]).resolve())
        for item in items
    ]

    if cache_file.exists():
        with np.load(cache_file, allow_pickle=False) as cached:
            if cached["paths"].tolist() == paths:
                print("Loading features from cache...")
                return cached["features"]

    print("Cache not found or dataset changed. Extracting features...")

    features = extract_features(items, bins)

    np.savez_compressed(
        cache_file,
        features=features,
        paths=np.array(paths)
    )

    print(f"Features saved to: {cache_file}")

    return features


def cosine_similarity_matrix(features):
    """Calculate a full pairwise cosine similarity matrix."""

    features = features.astype(np.float32)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    features = features / np.maximum(norms, 1e-12)

    return features @ features.T


def greedy_similarity_order(similarity, start=0):
    """Greedy ordering using an existing similarity matrix."""

    n = len(similarity)

    if n == 0:
        return []

    current = max(0, min(int(start), n - 1))
    unused = np.ones(n, dtype=bool)
    unused[current] = False

    order = [current]

    for _ in range(n - 1):
        scores = similarity[current].copy()
        scores[~unused] = -np.inf

        current = int(np.argmax(scores))
        order.append(current)
        unused[current] = False

    return order


def greedy_similarity_order_batched(features, start=0, batch_size=2048):
    """
    Greedy ordering without storing an N x N similarity matrix.

    Similarities are calculated in batches to reduce memory usage.
    Exact greedy ordering still requires quadratic computation.
    """

    features = features.astype(np.float32)

    norms = np.linalg.norm(features, axis=1, keepdims=True)
    features = features / np.maximum(norms, 1e-12)

    n = len(features)

    if n == 0:
        return []

    current = max(0, min(int(start), n - 1))

    unused = np.ones(n, dtype=bool)
    unused[current] = False

    order = [current]

    for step in range(n - 1):
        best_index = -1
        best_score = -np.inf

        for begin in range(0, n, batch_size):
            end = min(begin + batch_size, n)

            scores = features[begin:end] @ features[current]

            local_unused = unused[begin:end]
            scores = np.where(local_unused, scores, -np.inf)

            local_index = int(np.argmax(scores))
            local_score = float(scores[local_index])

            if local_score > best_score:
                best_score = local_score
                best_index = begin + local_index

        if best_index < 0:
            break

        current = best_index
        order.append(current)
        unused[current] = False

        if (step + 1) % 100 == 0:
            print(f"Similarity ordering: {step + 1}/{n - 1}")

    return order
