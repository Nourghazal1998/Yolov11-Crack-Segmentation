import os
import cv2
import numpy as np
from ultralytics import YOLO

# ========== CONFIG ==========
input_folder = r"C:\Users\Nour\Desktop\Crack Segmentation\test\test images"  # Folder with images (.tif or .png)
output_folder = r"C:\Users\Nour\Desktop\Crack Segmentation\test\output images 2"  # Output folder for predictions
model_path = r"C:\Users\Nour\Desktop\Crack Segmentation\TD.pt"  # YOLOv11 model path

# Tile (slice) size and overlap 
SLICE_SIZE = 240  # Adjust based on model training
OVERLAP = 100  # Helps avoid missing segmentation details

# Ensure output folder exists
os.makedirs(output_folder, exist_ok=True)   

# Load YOLOv11 segmentation model
model = YOLO(model_path)

# Function to slice images into overlapping tiles
def slice_image(image, slice_size, overlap):
    height, width = image.shape[:2]
    step = slice_size - overlap
    slices = []
    positions = []

    for y in range(0, height, step):
        for x in range(0, width, step):
            x_end = min(x + slice_size, width)
            y_end = min(y + slice_size, height)

            slice_img = image[y:y_end, x:x_end]
            slices.append(slice_img)
            positions.append((x, y))

    return slices, positions

# Function to merge segmented slices into full image
def merge_slices(original_image, segmented_slices, positions):
    output_image = np.zeros_like(original_image)  # Empty canvas

    for seg_slice, (x, y) in zip(segmented_slices, positions):
        h, w = seg_slice.shape[:2]
        output_image[y:y+h, x:x+w] = seg_slice  # Paste segmented slice

    return output_image

# Process all .tif and .png images in the input folder
for filename in os.listdir(input_folder):
    if filename.lower().endswith((".tif", ".png", ".jpg", ".jpeg", ".webp")):  # Supports .tif and .png
        image_path = os.path.join(input_folder, filename)

        # Determine output file format
        if filename.lower().endswith(".tif"):
            output_path = os.path.join(output_folder, filename.replace(".tif", "_segmentation.jpg"))
        elif filename.lower().endswith(".png"):
            output_path = os.path.join(output_folder, filename.replace(".png", "_segmentation.jpg"))
        elif filename.lower().endswith(".jpg"):
            output_path = os.path.join(output_folder, filename.replace(".jpg", "_segmentation.jpg"))
        elif filename.lower().endswith(".jpeg"):
            output_path = os.path.join(output_folder, filename.replace(".jpeg", "_segmentation.jpg"))
        elif filename.lower().endswith(".webp"):
            output_path = os.path.join(output_folder, filename.replace(".webp", "_segmentation.jpg"))

        # Read image
        image = cv2.imread(image_path)

        if image is None:
            print(f"❌ Error loading {filename}, skipping...")
            continue

        # Case 1: Small images (≤ SLICE_SIZE) - process directly
        if image.shape[0] <= SLICE_SIZE and image.shape[1] <= SLICE_SIZE:
            results = model(image, conf=0.01, iou=0.01, task="segment")
            if results:
                segmented_image = results[0].plot(labels=False, boxes=False)
                cv2.imwrite(output_path, segmented_image)
            continue  # Skip to next image

        # Case 2: Large images - slice into tiles
        slices, positions = slice_image(image, SLICE_SIZE, OVERLAP)

        segmented_slices = []
        for slice_img in slices:
            results = model(slice_img, conf=0.1, iou=0.5, task="segment")
            if results:
                segmented_slices.append(results[0].plot(labels=False, boxes=False))
            else:
                segmented_slices.append(slice_img)  # Keep original slice if no segmentation

        # Merge segmented slices back into full image
        output_image = merge_slices(image, segmented_slices, positions)

        # Save the final merged image
        cv2.imwrite(output_path, output_image)

print("✅ YOLOv11 Segmentation Complete! Check the output folder.")