import os
import cv2
import numpy as np

def draw_annotations(image_folder, annotation_folder, output_folder):
    # Ensure the output folder exists
    os.makedirs(output_folder, exist_ok=True)

    # Get all image files in the image folder
    image_files = [f for f in os.listdir(image_folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))]

    for image_file in image_files:
        image_path = os.path.join(image_folder, image_file)

        # Corresponding annotation file
        txt_filename = os.path.splitext(image_file)[0] + ".txt"
        txt_path = os.path.join(annotation_folder, txt_filename)

        # Load the image
        image = cv2.imread(image_path)
        if image is None:
            print(f"Warning: Could not open image {image_file}. Skipping...")
            continue
        
        height, width, _ = image.shape  # Get image dimensions

        # Check if annotation file exists
        if not os.path.exists(txt_path) or os.stat(txt_path).st_size == 0:
            # Save the image without drawing (empty annotation)
            output_image_path = os.path.join(output_folder, image_file)
            cv2.imwrite(output_image_path, image)
            continue

        # Read annotation file
        with open(txt_path, "r") as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split()
            if len(parts) < 3:
                continue  # Skip invalid lines
            
            class_id = parts[0]  # Always "0" for cracks
            points = np.array([float(x) for x in parts[1:]]).reshape(-1, 2)  # Convert to (x, y) pairs
            
            # Convert normalized coordinates to image pixel coordinates
            points[:, 0] *= width  # Scale x-coordinates
            points[:, 1] *= height  # Scale y-coordinates
            points = points.astype(int)  # Convert to integer
            
            # Draw polygon on image with green color
            cv2.polylines(image, [points], isClosed=True, color=(0, 255, 0), thickness=2)

        # Save the annotated image
        output_image_path = os.path.join(output_folder, image_file)
        cv2.imwrite(output_image_path, image)

    print(f"Annotated images saved in: {output_folder}")

# Example Usage
if __name__ == "__main__":
    image_folder = r"C:\Users\Nour\Desktop\Crack Segmentation\archive\crack_segmentation_dataset\test images"
    annotation_folder = r"C:\Users\Nour\Desktop\Crack Segmentation\archive\crack_segmentation_dataset\test txt"
    output_folder = r"C:\Users\Nour\Desktop\Crack Segmentation\archive\crack_segmentation_dataset"
    draw_annotations(image_folder, annotation_folder, output_folder)