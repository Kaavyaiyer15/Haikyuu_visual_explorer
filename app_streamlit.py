
import streamlit as st
import numpy as np
from pathlib import Path

from image_utils import discover_images
from mosaic import create_mosaic
from clip_similarity import get_cached_clip_features


# Page configuration
st.set_page_config(
    page_title="Haikyuu Visual Explorer",
    page_icon="🏐",
    layout="wide"
)

st.title("🏐 Haikyuu Visual Explorer")
st.write(
    "Explore the Haikyuu image dataset through mosaics, "
    "scanning patterns and visual similarity."
)


# Load dataset and CLIP features
@st.cache_data
def load_items():
    return discover_images(Path("haikyuu_images"))


items = load_items()

st.write(f"**Total images in dataset:** {len(items)}")


@st.cache_data
def load_clip_features(paths):
    selected_items = [
        {
            "path": path,
            "filename": Path(path).name,
            "category": ""
        }
        for path in paths
    ]
    return get_cached_clip_features(selected_items)


search_items = items
clip_features = load_clip_features(
    tuple(str(Path(item["path"]).resolve()) for item in search_items)
)


# Navigation tabs
mosaic_tab, explorer_tab = st.tabs(
    ["Mosaic Explorer", "Image Explorer"]
)


# --------------------------------
# MOSAIC EXPLORER
# --------------------------------

with mosaic_tab:

    st.header("Generate a Mosaic")

    col1, col2, col3 = st.columns(3)

    with col1:
        image_count = st.number_input(
            "Number of images to display",
            min_value=1,
            max_value=len(items),
            value=500,
            step=100
        )

    with col2:
        ordering = st.selectbox(
            "Image ordering",
            ["original", "random", "similarity", "clip"]
        )

    with col3:
        pattern = st.selectbox(
            "Scanning pattern",
            ["raster", "zigzag", "spiral", "hilbert"]
        )

    if st.button("Generate Mosaic"):

        with st.spinner("Generating mosaic..."):

            output_path = "outputs/streamlit_mosaic.jpg"

            create_mosaic(
                items=items,
                output_path=output_path,
                columns=25,
                thumb_size=128,
                max_images=image_count,
                ordering=ordering,
                pattern=pattern
            )

        st.image(
            output_path,
            caption=f"{image_count} images | {ordering} ordering | {pattern} pattern",
            use_container_width=True
        )


# --------------------------------
# IMAGE EXPLORER
# --------------------------------

with explorer_tab:

    st.header("Explore Individual Images")

    image_labels = [
        f"{i} | {item['filename']} | Category: {item['category']}"
        for i, item in enumerate(search_items)
    ]

    selected_label = st.selectbox(
        "Select an image",
        image_labels
    )

    selected_index = int(selected_label.split("|")[0].strip())
    selected_item = search_items[selected_index]

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            selected_item["path"],
            caption=selected_item["filename"],
            use_container_width=True
        )

    with col2:
        st.subheader("Image Metadata")
        st.write(f"**Filename:** {selected_item['filename']}")
        st.write(f"**Category ID:** {selected_item['category']}")
        st.write(f"**Dataset index:** {selected_index}")

    st.subheader("Find Visually Similar Images")

    number_of_results = st.slider(
        "Number of similar images",
        min_value=1,
        max_value=10,
        value=5
    )

    if st.button("Find Similar Images"):

        similarities = clip_features @ clip_features[selected_index]

        similarities[selected_index] = -1

        nearest_indices = np.argsort(similarities)[::-1][
            :number_of_results
        ]

        columns = st.columns(5)

        for position, index in enumerate(nearest_indices):

            item = search_items[index]

            with columns[position % 5]:

                st.image(item["path"])

                st.caption(
                    f"Category: {item['category']}\n\n"
                    f"Similarity: {similarities[index]:.3f}"
                )
