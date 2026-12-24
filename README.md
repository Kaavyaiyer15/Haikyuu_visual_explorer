# Haikyuu Visual Explorer

An interactive visual exploration system for the Haikyuu!! image collection.

This project explores how a large collection of anime images can be organised and examined using image-processing techniques and visual feature representations. It generates image mosaics using different ordering strategies and scanning patterns, and provides interactive interfaces for exploring images and retrieving visually similar items.

The project investigates how different feature representations influence the way images are compared and arranged.

> **Central question:** How do different visual representations and arrangement strategies change the way we explore and understand a large collection of images?

## Student Details

- **Name:** Kaavya Iyer
- **University:** Krea University
- **Project Type:** Individual Project

## Project Demo

[Watch the Haikyuu Visual Explorer Demonstration](https://youtu.be/kXfmQd6hZ6M)
---

## Project Highlights

- Dataset preparation and image metadata generation with stable image IDs.
- Processing of 19,919 images across 63 category folders.
- Thumbnail generation and caching for efficient image display.
- RGB colour histograms for handcrafted image features.
- CLIP embeddings using a pretrained OpenCLIP model.
- Cosine similarity for comparing image feature representations.
- Multiple image ordering strategies:
  - Original
  - Random
  - RGB histogram similarity
  - CLIP similarity
- Four image scanning patterns:
  - Raster
  - Zigzag
  - Spiral
  - Hilbert
- Interactive image exploration and similar-image retrieval.
- Three implementations:
  - Native Python
  - Gradio
  - Streamlit

---

## Dataset

The project uses the [Haikyuu!! dataset from BangumiBase](https://huggingface.co/datasets/BangumiBase/haikyuu).

The downloaded collection contains **19,919 PNG images** organised into 63 folders. The folders use numeric category identifiers (`-1` and `0`–`61`).

A metadata file is generated to associate each image with a stable image ID, its file path, and its category identifier.

### Dataset preparation

The preparation pipeline includes:

1. Discovering image files within the dataset folders.
2. Assigning stable IDs to images.
3. Recording image paths and category IDs in `metadata.csv`.
4. Checking image readability and dimensions.
5. Generating square thumbnails for consistent mosaic display.
6. Caching thumbnails to avoid repeatedly processing the original images.

The project uses the [Haikyuu!! image dataset from BangumiBase](https://huggingface.co/datasets/BangumiBase/haikyuu), which is listed as MIT-licensed on Hugging Face. However, the licensing status of the underlying Haikyuu!! images has not been independently verified. The dataset is therefore not redistributed with this repository. Users should consult the original dataset source and verify applicable usage and copyright conditions before downloading or reusing the images.

---

## Methodology

### 1. Image representation

Two feature representations are used to examine visual similarity.

#### RGB colour histograms

Each image is represented using a histogram of its red, green, and blue colour channels.

The implementation uses 32 bins per channel, producing a **96-dimensional feature vector**.

These histograms describe the distribution of colours in an image. They provide a relatively simple way to compare images based on their colour composition, but do not explicitly capture object identity or spatial structure.

#### CLIP image embeddings

The project also uses OpenCLIP with the `ViT-B-32` architecture and the `laion2b_s34b_b79k` pretrained weights.

Each image is represented by a **512-dimensional embedding**.

Unlike colour histograms, CLIP embeddings are learned visual representations that can capture more complex visual patterns. However, similarity in embedding space should not automatically be interpreted as proof that two images depict the same character.

### 2. Similarity computation

Cosine similarity is used to compare feature vectors.

\[
\operatorname{similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

Higher cosine similarity indicates that two feature vectors point in more similar directions.

The resulting similarity scores are used to determine which images are placed next to one another in similarity-based arrangements and to retrieve images similar to a selected image.

### 3. Image ordering

The project supports four ordering strategies:

| Ordering | Description |
|---|---|
| Original | Retains the dataset's discovered image order. |
| Random | Shuffles the images before arranging them. |
| RGB similarity | Orders images using RGB histogram similarity. |
| CLIP similarity | Orders images using CLIP embedding similarity. |

Similarity-based ordering uses a greedy nearest-neighbour approach: starting from an image, it repeatedly selects the most similar unused image.

This is a heuristic ordering strategy rather than a globally optimal two-dimensional arrangement.

### 4. Scanning patterns

After the images have been ordered, a scanning pattern determines where each image is placed on the mosaic.

| Pattern | Description |
|---|---|
| Raster | Moves from left to right, row by row. |
| Zigzag | Alternates direction between consecutive rows. |
| Spiral | Moves inward from the outer boundary. |
| Hilbert | Uses a space-filling curve to determine placement order. |

Separating image ordering from image placement makes it possible to examine how different scanning patterns affect the final visual arrangement without changing the underlying image ordering.

---

## Visual Results

The following section presents the mosaics and interactive exploration results generated by the project.

### Scanning patterns

The same set of images is arranged using four different scanning patterns.

#### Raster
![Raster Mosaic](outputs/mosaics/raster_mosaic.jpg)

#### Zigzag
![Zigzag Mosaic](outputs/mosaics/zigzag_mosaic.jpg)

#### Spiral
![Spiral Mosaic](outputs/mosaics/spiral_mosaic.jpg)

#### Hilbert
![Hilbert Mosaic](outputs/mosaics/hilbert_mosaic.jpg)


### Interactive Image Exploration

The project provides two interactive applications, built using Gradio and Streamlit, for exploring the dataset.

#### Gradio Application

**Mosaic Explorer**

![Gradio Mosaic Explorer](assets/screenshots/gradio_mosaic.png)

**Image Explorer**

![Gradio Image Explorer](assets/screenshots/gradio_explorer.png)

#### Streamlit Application

**Mosaic Explorer**

![Streamlit Mosaic Explorer](assets/screenshots/streamlit_mosaic.png)

**Image Explorer**

![Streamlit Image Explorer](assets/screenshots/streamlit_explorer.png)

### Observations


### Observations

The visualisations revealed several patterns in the dataset and demonstrated how the choice of feature representation affects image similarity.

**1. Uneven category distribution**

The dataset is not evenly distributed across its 63 category folders. Some categories contain substantially more images than others. For example, category 0 contains 4,856 images, while category 25 contains 2,198 and category 3 contains 1,893. This imbalance is visible in the category distribution graph and means that some categories are much more prominent in the collection.

**2. RGB and CLIP represent similarity differently**

The RGB histogram and CLIP similarity heatmaps show different similarity patterns for the same sample of images. RGB histograms compare colour distributions, so images with similar dominant colours can appear similar even when their content differs. CLIP uses learned visual embeddings and can capture more complex visual characteristics. However, neither representation guarantees that two images depict the same character or scene.

**3. Similar-image retrieval can reveal visual relationships**

The Image Explorer retrieves images using cosine similarity between CLIP embeddings. In the inspected example, the selected image and its retrieved results shared volleyball-related visual content and similar scene characteristics. This suggests that the embedding representation can retrieve visually related frames, although the similarity score alone does not establish semantic identity.

**4. Scanning patterns change the visual layout**

Raster, zigzag, spiral and Hilbert patterns place images in different spatial sequences. The same collection can therefore produce noticeably different mosaic structures depending on the scanning pattern. The pattern determines image placement, while the ordering strategy determines which images appear consecutively.

**5. PCA shows that the embedding space is complex**

The two-dimensional PCA projection of the CLIP embeddings shows substantial overlap among the displayed categories. This indicates that the first two principal components do not cleanly separate the categories. However, this is only a two-dimensional projection of the original 512-dimensional embeddings; it does not establish that the full embedding space cannot distinguish the images.

Overall, the experiments show that visual exploration depends on both the feature representation and the arrangement method. Different representations emphasise different aspects of an image collection, and no single similarity measure captures every kind of visual relationship.


### Visual Analysis

#### Dataset Category Distribution
![Dataset Category Distribution](assets/category_distribution.png)

#### PCA of CLIP Image Embeddings
![PCA of CLIP Image Embeddings](assets/clip_pca.png)

#### Cumulative Explained Variance
![Cumulative Explained Variance](assets/clip_explained_variance.png)

#### RGB vs CLIP Similarity
![RGB vs CLIP Similarity](assets/rgb_vs_clip_similarity.png)

---

## Repository Structure

```text
Haikyuu_Project/
├── assets/
│   ├── mosaics/
│   │   ├── raster_mosaic.jpg
│   │   ├── zigzag_mosaic.jpg
│   │   ├── spiral_mosaic.jpg
│   │   └── hilbert_mosaic.jpg
│   ├── screenshots/
│   │   ├── gradio_mosaic.png
│   │   ├── gradio_explorer.png
│   │   ├── streamlit_mosaic.png
│   │   └── streamlit_explorer.png
│   ├── category_distribution.png
│   ├── clip_explained_variance.png
│   ├── clip_pca.png
│   └── rgb_vs_clip_similarity.png
├── tests/
│   ├── test_clip.py
│   ├── test_clip_mosaic.py
│   ├── test_patterns.py
│   ├── test_random.py
│   ├── test_similarity.py
│   ├── test_similarity_mosaic.py
│   └── test_thumbnails.py
├── app_gradio.py
├── app_streamlit.py
├── build_clip_cache.py
├── clip_similarity.py
├── create_graphs.py
├── create_metadata.py
├── download_haikyuu.py
├── generate_thumbnails.py
├── image_utils.py
├── inspect_images.py
├── mosaic.py
├── run_mosaic.py
├── similarity.py
├── metadata.csv
├── requirements.txt
└── README.md
```

---

## Setup

### Requirements

- Python 3.14
- pip
- A compatible PyTorch installation
- Sufficient storage for the dataset and generated feature caches

The project can run on a CPU. CLIP feature extraction may take longer without a GPU.

### 1. Clone the repository

```bash
git clone https://github.com/Kaavyaiyer15/Haikyuu_visual_explorer
cd Haikyuu_visual_explorer
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv haikyuu
.\haikyuu\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Obtain the dataset

Download the dataset from the original [Hugging Face dataset page](https://huggingface.co/datasets/BangumiBase/haikyuu) and follow the expected folder structure used by the project.

The dataset files are excluded from this repository because of their size and the need to follow the source dataset's usage conditions.

---

## Running the Project

Run the following commands from the project root.

### 1. Generate metadata

```powershell
python create_metadata.py
```

This creates `metadata.csv`, containing image IDs, file paths, and category identifiers.

### 2. Generate thumbnails

```powershell
python generate_thumbnails.py
```

This generates and caches thumbnails for the dataset.

### 3. Generate CLIP features

```powershell
python build_clip_cache.py
```

This extracts and caches CLIP image embeddings. The first run may take some time.

### 4. Generate a mosaic using native Python

The native implementation supports different image counts, ordering methods, and scanning patterns.

```powershell
python run_mosaic.py --count 500 --ordering clip --pattern raster
```

Other available options include:

```text
--count       Number of images to display
--ordering    original / random / similarity / clip
--pattern     raster / zigzag / spiral / hilbert
--columns     Number of columns
--size        Thumbnail size
--output      Output image path
```

For example:

```powershell
python run_mosaic.py --count 500 --ordering random --pattern spiral
```

### 5. Run the Gradio application

```powershell
python app_gradio.py
```

### 6. Run the Streamlit application

```powershell
streamlit run app_streamlit.py
```

Both applications provide controls for generating mosaics and exploring images using similarity-based retrieval.

---

## Caching

To avoid repeating expensive computations, the project stores generated thumbnails and feature representations locally.

- Thumbnails are stored under `cache/thumbnails/`.
- RGB histogram features are stored under `cache/features/`.
- CLIP embeddings are stored under `cache/features/`.

These generated files are excluded from the Git repository. They can be recreated by running the corresponding preparation and feature-extraction scripts.

---

## Limitations

- Similarity depends on the chosen feature representation and may not always correspond to human-perceived similarity.
- RGB histograms capture colour distributions but do not represent spatial structure or character identity.
- CLIP embeddings capture richer visual patterns but do not guarantee that retrieved images depict the same character.
- The greedy nearest-neighbour ordering is a heuristic and does not guarantee a globally optimal mosaic.
- The dataset contains a large number of images, so feature extraction and similarity computations can require substantial time and storage.
- The dataset's numeric category IDs are retained as identifiers rather than interpreted as character labels.

---
## Collaboration Disclosure

This project was completed individually. No other students collaborated on the implementation.

## AI Use and Disclosure

ChatGPT (OpenAI) was used as a development assistant during this project.

AI assistance supported:
- Understanding image feature extraction, colour histograms, CLIP embeddings, cosine similarity, and image arrangement methods.
- Exploring implementation approaches and project structure.
- Assisting with Python code development, debugging, and error resolution.
- Improving the Gradio and Streamlit interfaces.
- Preparing project documentation and report content.

AI-generated suggestions and code were reviewed and adapted during implementation. The project scripts were executed locally, and generated mosaics, feature dimensions, and application functionality were checked. Visual observations and conclusions are based on examination of the project's outputs rather than being accepted solely from AI-generated interpretations.

The final implementation, observations, and conclusions are the responsibility of the project author.

---

## Project Demonstration

**YouTube video:** <!-- Add your approximately 3-minute project demonstration link here. -->

