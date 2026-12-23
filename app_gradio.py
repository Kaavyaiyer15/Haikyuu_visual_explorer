
import gradio as gr
from pathlib import Path
import numpy as np
from PIL import Image

from image_utils import discover_images
from mosaic import create_mosaic
from clip_similarity import get_cached_clip_features


# Load dataset
IMAGE_DIR = Path("haikyuu_images")
items = discover_images(IMAGE_DIR)

# Use all images for the initial similarity explorer
search_items = items
clip_features = get_cached_clip_features(search_items)

# Create readable dropdown labels
image_choices = [
    f"{i} | {item['filename']} | Category: {item['category']}"
    for i, item in enumerate(search_items)
]


def generate(image_count, ordering, pattern):
    output_path = "outputs/gradio_mosaic.jpg"

    create_mosaic(
        items=items,
        output_path=output_path,
        columns=25,
        thumb_size=128,
        max_images=int(image_count),
        ordering=ordering,
        pattern=pattern
    )

    return output_path


def inspect_image(choice):
    if choice is None:
        return None, "No image selected."

    index = int(choice.split("|")[0].strip())
    item = search_items[index]

    details = (
        f"**Filename:** {item['filename']}\n\n"
        f"**Category ID:** {item['category']}\n\n"
        f"**Dataset index:** {index}"
    )

    return item["path"], details


def find_similar(choice, number_of_results):
    if choice is None:
        return []

    index = int(choice.split("|")[0].strip())

    # Compare the selected image with all images in the search collection
    similarities = clip_features @ clip_features[index]

    # Exclude the selected image itself
    similarities[index] = -1

    nearest_indices = np.argsort(similarities)[::-1][
        :int(number_of_results)
    ]

    results = []

    for i in nearest_indices:
        results.append(
            (
                search_items[i]["path"],
                f"Category: {search_items[i]['category']} | "
                f"Similarity: {similarities[i]:.3f}"
            )
        )

    return results


with gr.Blocks(title="Haikyuu Visual Explorer") as app:

    gr.Markdown("# Haikyuu Visual Explorer")
    gr.Markdown(
        "Explore the Haikyuu image dataset using mosaics, "
        "scanning patterns and visual similarity."
    )

    gr.Markdown(f"**Total images in dataset:** {len(items)}")

    with gr.Tab("Mosaic Explorer"):

        with gr.Row():

            image_count = gr.Number(
                value=500,
                minimum=1,
                maximum=len(items),
                step=1,
                precision=0,
                label="Number of images to display"
            )

            ordering = gr.Dropdown(
                choices=[
                    "original",
                    "random",
                    "similarity",
                    "clip"
                ],
                value="original",
                label="Image ordering"
            )

            pattern = gr.Dropdown(
                choices=[
                    "raster",
                    "zigzag",
                    "spiral",
                    "hilbert"
                ],
                value="raster",
                label="Scanning pattern"
            )

        generate_button = gr.Button("Generate Mosaic")
        output_image = gr.Image(label="Generated Mosaic", type="filepath")

        generate_button.click(
            fn=generate,
            inputs=[image_count, ordering, pattern],
            outputs=output_image
        )

    with gr.Tab("Image Explorer"):

        selected_image = gr.Dropdown(
            choices=image_choices,
            value=image_choices[0],
            label="Select an image"
        )

        with gr.Row():
            original_image = gr.Image(label="Selected Image")
            metadata = gr.Markdown()

        selected_image.change(
            fn=inspect_image,
            inputs=selected_image,
            outputs=[original_image, metadata]
        )

        gr.Markdown("### Find visually similar images")

        number_of_results = gr.Slider(
            minimum=1,
            maximum=10,
            value=5,
            step=1,
            label="Number of similar images"
        )

        similar_button = gr.Button("Find Similar Images")

        similar_gallery = gr.Gallery(
            label="Similar Images",
            columns=5,
            height="auto"
        )

        similar_button.click(
            fn=find_similar,
            inputs=[selected_image, number_of_results],
            outputs=similar_gallery
        )


if __name__ == "__main__":
    app.launch()
