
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


@st.cache_resource
def load_clip_features():
    selected_items = [
        {
            "path": str(Path(item["path"]).resolve()),
            "filename": item["filename"],
            "category": item["category"]
        }
        for item in items
    ]

    return get_cached_clip_features(selected_items)


# Navigation tabs
page = st.radio(
    "Navigation",
    ["Mosaic Explorer", "Image Explorer"],
    horizontal=True
)


# --------------------------------
# MOSAIC EXPLORER
# --------------------------------

if page == "Mosaic Explorer":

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

elif page == "Image Explorer":
    search_items = items
    clip_features = load_clip_features()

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

    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(
            selected_item["path"],
            caption=selected_item["filename"],
            width=350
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

        columns = st.columns(5, gap="small")

        for position, index in enumerate(nearest_indices):

            item = search_items[index]

            with columns[position]:

                st.image(item["path"], width=140)

                st.caption(f"Category: {item['category']}")
                st.caption(f"Similarity: {similarities[index]:.3f}")