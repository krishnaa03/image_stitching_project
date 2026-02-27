# Image Stitching Project

This project implements an automated image stitching pipeline to create panoramas from multiple overlapping images. It uses techniques like Harris Corner Detection, Adaptive Non-Maximal Suppression (ANMS), Multi-Scale Oriented Patches (MOPS) descriptors, and RANSAC for robust homography estimation.

## Features

-   **Keypoint Detection:** Harris Corner Detection with ANMS for uniform distribution.
-   **Feature Matching:** MOPS descriptors for rotation-invariant matching.
-   **Robust Alignment:** RANSAC algorithm to filter outliers and estimate homography.
-   **Seamless Stitching:** Perspective warping and blending to create the final panorama.

## Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/yourusername/image_stitching_project.git
    cd image_stitching_project
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

You can use the `stitch.py` script to stitch two images together:

```bash
python stitch.py --img1 samples/1/a.jpg --img2 samples/1/b.jpg --output result.jpg
```

### Arguments

-   `--img1`: Path to the first image (left).
-   `--img2`: Path to the second image (right).
-   `--output`: Path to save the stitched output image (default: `output.jpg`).
-   `--show`: Optional flag to display the result using matplotlib.

## Gallery

*(Add example screenshots of input images and the final stitched panorama here)*

## References

-   Brown, M., Szeliski, R., & Winder, S. (2005). Multi-image matching using multi-scale oriented patches.
-   Harris, C., & Stephens, M. (1988). A combined corner and edge detector.
