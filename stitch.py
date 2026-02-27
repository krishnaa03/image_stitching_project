#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import numpy as np
import cv2
import matplotlib.pyplot as plt
import skimage.feature
from scipy.spatial.distance import cdist

# Import project modules
from harris import corner_harris, peak_local_max
import main as core

def get_keypoints(im, n=1000):
    """
    Detect Harris corners and apply Adaptive Non-Maximal Suppression (ANMS)
    to select the top n keypoints.
    Logic adapted from auto_stitching.ipynb.
    """
    if len(im.shape) == 3:
        im_gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    else:
        im_gray = im

    # 1. Compute Harris Corners
    h = skimage.feature.corner_harris(im_gray)
    
    # 2. Find peaks
    coords = skimage.feature.peak_local_max(h, min_distance=5, threshold_rel=0.001, exclude_border=30)
    
    if len(coords) == 0:
        return np.array([])

    # 3. Adaptive Non-Maximal Suppression (ANMS)
    # Calculate distances between all pairs of corners
    dist = cdist(coords, coords)
    
    c_robust = 0.9
    strength = h[coords[:,0], coords[:,1]]
    
    # Create matrices for comparison
    ver = np.tile(strength, (strength.shape[0], 1))
    hor = np.transpose(ver)
    
    # Find points that are significantly stronger
    mask = (ver < c_robust * hor)
    
    INF = 1e8
    dist[~mask] = INF
    
    # For each point, find the minimum distance to a stronger point
    minimum_distance = np.min(dist, axis=1)
    
    # Sort indices by this radius (descending)
    sorted_indices = np.argsort(minimum_distance)[::-1]
    
    # Select top n points
    trimmed = sorted_indices[:n]
    best_coords = coords[trimmed]
    
    return best_coords

def stitch_pipeline(img1_path, img2_path, output_path, show_result=False):
    """
    Full image stitching pipeline.
    """
    print(f"Loading images:\n  Left: {img1_path}\n  Right: {img2_path}")
    
    im1 = cv2.imread(str(img1_path))
    im2 = cv2.imread(str(img2_path))

    if im1 is None:
        print(f"Error: Could not load image {img1_path}")
        return
    if im2 is None:
        print(f"Error: Could not load image {img2_path}")
        return

    # 1. Feature Extraction (ANMS)
    print("Detecting features...")
    pts1 = get_keypoints(im1)
    pts2 = get_keypoints(im2)
    print(f"  Image 1 keypoints: {len(pts1)}")
    print(f"  Image 2 keypoints: {len(pts2)}")

    if len(pts1) == 0 or len(pts2) == 0:
        print("Error: No keypoints found.")
        return

    # 2. Feature Description (MOPS)
    print("Computing descriptors...")
    # main.get_mops expects (n, 2) array
    patches1 = core.get_mops(im1, pts1)
    patches2 = core.get_mops(im2, pts2)

    # 3. Feature Matching
    print("Matching features...")
    # Note: main.match_patches expects points in (2, N) format based on how it indexes
    matched_pts1, matched_pts2 = core.match_patches(patches1, patches2, pts1.T, pts2.T)
    num_matches = matched_pts1.shape[1]
    print(f"  Matches found: {num_matches}")

    if num_matches < 4:
        print("Error: Not enough matches to compute homography (need at least 4).")
        return

    # 4. RANSAC for Homography
    print("Running RANSAC...")
    # ransac expects points in (2, N) format
    H = core.ransac(matched_pts1, matched_pts2)
    
    if H is None:
        print("Error: RANSAC failed to find a valid homography.")
        return

    print("Homography computed.")

    # 5. Warping and Stitching
    print("Warping and stitching...")
    # core.get_warped_images expects a list of images and a list of homographies
    # For the left image (im1), H is identity?
    # Wait, usually we warp one to the other.
    # In main.py: get_warped_images(images, Hs)
    # auto_stitching.ipynb passes: [im1, im2], [np.eye(3), H]
    
    warped_images = core.get_warped_images([im1, im2], [np.eye(3), H])
    
    final_image = core.stitch_images(warped_images)
    
    # Save output
    cv2.imwrite(str(output_path), final_image)
    print(f"Result saved to {output_path}")

    if show_result:
        plt.figure(figsize=(10, 5))
        plt.imshow(cv2.cvtColor(final_image, cv2.COLOR_BGR2RGB))
        plt.title("Stitched Panorama")
        plt.axis('off')
        plt.show()

def main():
    parser = argparse.ArgumentParser(description="Image Stitching Tool")
    parser.add_argument("--img1", required=True, help="Path to the first image (left)")
    parser.add_argument("--img2", required=True, help="Path to the second image (right)")
    parser.add_argument("--output", default="output.jpg", help="Path to save the result")
    parser.add_argument("--show", action="store_true", help="Display the result window")
    
    args = parser.parse_args()
    
    stitch_pipeline(args.img1, args.img2, args.output, args.show)

if __name__ == "__main__":
    main()
