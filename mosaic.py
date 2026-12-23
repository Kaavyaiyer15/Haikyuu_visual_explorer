
from pathlib import Path
from PIL import Image
from image_utils import discover_images, make_thumbnail
import math
import random
from similarity import (
    get_cached_features,
    greedy_similarity_order_batched
)

from clip_similarity import get_cached_clip_features
import numpy as np


def get_positions(rows, columns, pattern):
    """Return grid positions in the selected scanning order."""

    if pattern == "raster":
        return [
            (r, c)
            for r in range(rows)
            for c in range(columns)
        ]

    elif pattern == "zigzag":
        return [
            (r, c)
            for r in range(rows)
            for c in (
                range(columns)
                if r % 2 == 0
                else range(columns - 1, -1, -1)
            )
        ]

    elif pattern == "spiral":
        positions = []
        top, bottom = 0, rows - 1
        left, right = 0, columns - 1

        while top <= bottom and left <= right:
            for c in range(left, right + 1):
                positions.append((top, c))
            top += 1

            for r in range(top, bottom + 1):
                positions.append((r, right))
            right -= 1

            if top <= bottom:
                for c in range(right, left - 1, -1):
                    positions.append((bottom, c))
                bottom -= 1

            if left <= right:
                for r in range(bottom, top - 1, -1):
                    positions.append((r, left))
                left += 1

        return positions

    elif pattern == "hilbert":
        side = 1
        while side < max(rows, columns):
            side *= 2

        def d2xy(d):
            x = y = 0
            t = d
            s = 1

            while s < side:
                rx = 1 & (t // 2)
                ry = 1 & (t ^ rx)

                if ry == 0:
                    if rx == 1:
                        x, y = s - 1 - x, s - 1 - y
                    x, y = y, x

                x += s * rx
                y += s * ry
                t //= 4
                s *= 2

            return y, x

        return [
            (r, c)
            for r, c in (
                d2xy(d) for d in range(side * side)
            )
            if r < rows and c < columns
        ]

    else:
        raise ValueError(f"Unknown scanning pattern: {pattern}")


def create_mosaic(
    items,
    output_path="outputs/mosaic.jpg",
    columns=25,
    thumb_size=128,
    max_images=500,
    ordering="original",
    pattern="raster",
    seed=42
):
    """Create a mosaic using a selected image ordering and scan pattern."""

    if not items:
        raise ValueError("No images found.")

    if columns < 1 or thumb_size < 1:
        raise ValueError("Columns and thumbnail size must be positive.")

    selected = list(items)

    if max_images is not None:
        selected = selected[:max_images]

    # Determine image ordering
    if ordering == "random":
        random.Random(seed).shuffle(selected)

    elif ordering == "similarity":
        features = get_cached_features(selected)
        order = greedy_similarity_order_batched(features)
        selected = [selected[i] for i in order]

    elif ordering == "clip":
        features = get_cached_clip_features(selected)
        order = greedy_similarity_order_batched(features)
        selected = [selected[i] for i in order]

    elif ordering != "original":
        raise ValueError(f"Unknown ordering: {ordering}")

    # Calculate grid dimensions
    total = len(selected)
    rows = math.ceil(total / columns)

    # Determine grid positions
    positions = get_positions(rows, columns, pattern)

    canvas = Image.new(
        "RGB",
        (columns * thumb_size, rows * thumb_size),
        "white"
    )

    print(
        f"Creating mosaic: {total} images | "
        f"Ordering: {ordering} | Pattern: {pattern}"
    )

    for index, item in enumerate(selected):
        row, col = positions[index]

        thumbnail = make_thumbnail(
            item["path"],
            size=thumb_size
        )

        x = col * thumb_size
        y = row * thumb_size

        canvas.paste(thumbnail, (x, y))

        if (index + 1) % 100 == 0:
            print(f"Processed {index + 1}/{total}")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    canvas.save(output, "JPEG", quality=90)

    print(f"Mosaic saved to: {output.resolve()}")
    print(f"Canvas dimensions: {canvas.width} x {canvas.height}")

    return output


if __name__ == "__main__":
    items = discover_images()

    create_mosaic(
        items,
        output_path="outputs/raster_mosaic.jpg",
        columns=25,
        thumb_size=128,
        max_images=500,
        ordering="original",
        pattern="raster"
    )
