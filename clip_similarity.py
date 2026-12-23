
from pathlib import Path

import numpy as np
import torch
import open_clip
from PIL import Image, ImageOps


CACHE_DIR = Path("cache/features")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_clip_model():
    """Load pretrained CLIP model and image preprocessing."""

    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME,
        pretrained=PRETRAINED
    )

    model = model.to(DEVICE)
    model.eval()

    return model, preprocess



def extract_clip_features(items, batch_size=16):
    if not items:
        return np.empty((0, 512), dtype=np.float32)

    model, preprocess = load_clip_model()
    all_features = []

    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            batch_items = items[start:start + batch_size]
            image_tensors = []

            for item in batch_items:
                with Image.open(item["path"]) as image:
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    image_tensors.append(preprocess(image))

            batch = torch.stack(image_tensors).to(DEVICE)

            features = model.encode_image(batch)
            features = features / features.norm(
                dim=-1, keepdim=True
            )

            all_features.append(features.cpu().numpy())

            processed = min(start + batch_size, len(items))
            print(f"Processed {processed}/{len(items)} images")

    return np.vstack(all_features).astype(np.float32)


def get_cached_clip_features(items):
    cache_file = CACHE_DIR / "clip_vit_b32_features.npz"

    paths = [
        str(Path(item["path"]).resolve())
        for item in items
    ]

    existing_features = np.empty((0, 512), dtype=np.float32)
    existing_paths = []

    if cache_file.exists():
        with np.load(cache_file, allow_pickle=False) as cached:
            existing_paths = cached["paths"].tolist()
            existing_features = cached["features"]

    # Reuse the cache if it already contains the requested dataset
    if existing_paths == paths:
        print("Loading all CLIP features from cache...")
        return existing_features

    # Continue extraction if the existing cache is a prefix
    if (
        len(existing_paths) <= len(paths)
        and paths[:len(existing_paths)] == existing_paths
    ):
        remaining_items = items[len(existing_paths):]

        print(
            f"Reusing {len(existing_paths)} cached embeddings."
        )
        print(
            f"Extracting {len(remaining_items)} remaining embeddings..."
        )

        new_features = extract_clip_features(remaining_items)

        features = np.vstack([
            existing_features,
            new_features
        ])

    else:
        print("Dataset changed. Re-extracting CLIP features...")
        features = extract_clip_features(items)

    np.savez_compressed(
        cache_file,
        features=features,
        paths=np.array(paths)
    )

    print(f"CLIP features saved to {cache_file}")

    return features



def cosine_similarity_matrix(features):
    """Calculate full pairwise cosine similarity."""

    features = features.astype(np.float32)

    norms = np.linalg.norm(features, axis=1, keepdims=True)
    features = features / np.maximum(norms, 1e-12)

    return features @ features.T
