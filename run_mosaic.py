import argparse
from pathlib import Path

from image_utils import discover_images
from mosaic import create_mosaic


def main():
    parser = argparse.ArgumentParser(
        description="Generate a Haikyuu image mosaic."
    )

    parser.add_argument(
        "--count",
        type=int,
        default=500,
        help="Number of images to include."
    )

    parser.add_argument(
        "--ordering",
        choices=["original", "random", "similarity", "clip"],
        default="original",
        help="How images should be ordered."
    )

    parser.add_argument(
        "--pattern",
        choices=["raster", "zigzag", "spiral", "hilbert"],
        default="raster",
        help="Grid scanning pattern."
    )

    parser.add_argument(
        "--columns",
        type=int,
        default=25,
        help="Number of columns in the mosaic."
    )

    parser.add_argument(
        "--size",
        type=int,
        default=128,
        help="Thumbnail size in pixels."
    )

    parser.add_argument(
        "--output",
        default="outputs/native_mosaic.jpg",
        help="Output image path."
    )

    args = parser.parse_args()

    items = discover_images()

    if args.count < 1 or args.count > len(items):
        parser.error(f"Count must be between 1 and {len(items)}.")

    print(f"Dataset contains {len(items)} images.")
    print(f"Generating mosaic using {args.count} images...")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    create_mosaic(
        items=items,
        output_path=str(output_path),
        columns=args.columns,
        thumb_size=args.size,
        max_images=args.count,
        ordering=args.ordering,
        pattern=args.pattern
    )

    print(f"Mosaic saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()