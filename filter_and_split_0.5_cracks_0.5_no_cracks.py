#This program inputs 2 folders of masks and raw images and creates a 50% 50% crack and no crack images by deleting other files
#Use another program to delete the left raw images.
import os
import cv2
import random
import shutil

def filter_cracks_and_keep_equal_no_crack(raw_folder, mask_folder):
    """
    1. Identify which masks in `mask_folder` are completely white vs. have color.
    2. Keep all the crack masks/images (where the mask has color).
    3. Randomly select the same number of no-crack masks/images.
    4. Delete everything else.

    :param raw_folder: Path to the folder containing raw images
    :param mask_folder: Path to the folder containing corresponding mask images
    """

    # Get a list of all mask filenames
    mask_filenames = [f for f in os.listdir(mask_folder) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    # Lists to hold file names
    crack_files = []
    no_crack_files = []

    # Step 1: Classify masks as crack or no_crack
    for mask_name in mask_filenames:
        mask_path = os.path.join(mask_folder, mask_name)

        # Read the mask in color (BGR in OpenCV)
        mask_img = cv2.imread(mask_path, cv2.IMREAD_COLOR)

        # If the mask is entirely white => no_crack
        # Check if every pixel == [255, 255, 255]
        if (mask_img is not None) and (mask_img.shape[2] == 3):
            if (mask_img == 255).all():
                # completely white
                no_crack_files.append(mask_name)
            else:
                # has color (green or blue, or anything not white)
                crack_files.append(mask_name)
        else:
            # If for some reason the mask could not be read,
            # treat it as no_crack or skip. Adjust as needed.
            no_crack_files.append(mask_name)

    # Step 2: Keep all crack files
    crack_count = len(crack_files)
    print(f"Found {crack_count} mask(s) with cracks.")
    
    # Step 3: Randomly select the same number of no-crack files
    random.shuffle(no_crack_files)
    no_crack_to_keep = no_crack_files[:crack_count]  # keep as many no-cracks as cracks
    print(f"Keeping {len(no_crack_to_keep)} mask(s) without cracks.")

    # All files we want to keep
    keep_set = set(crack_files + no_crack_to_keep)

    # Step 4: Delete everything else
    # Any no_crack file beyond 'no_crack_to_keep' should be deleted
    no_crack_to_delete = no_crack_files[crack_count:]

    print(f"Deleting {len(no_crack_to_delete)} mask(s) without cracks.")
    
    for fname in no_crack_to_delete:
        # Delete mask
        mask_path = os.path.join(mask_folder, fname)
        if os.path.exists(mask_path):
            os.remove(mask_path)
        
        # Delete corresponding raw image
        # Make sure you match the same extension or handle multiple possible extensions
        # For simplicity, let's assume raw image extension is the same as mask extension.
        raw_path = os.path.join(raw_folder, fname)
        if os.path.exists(raw_path):
            os.remove(raw_path)

    # Similarly, any masks not in crack_files but not in the "keep" set
    # means something has gone wrong or it was never in the list.
    # If you want to handle more thorough cleanup, you could do it here.

    print("Process completed.")

if __name__ == "__main__":
    # Example usage
    raw_folder_path = r"F:\AAAA\Final Dataset\only rizz aug\aug_images\sahi"
    mask_folder_path = r"F:\AAAA\Final Dataset\only rizz aug\aug_masks\sahi"

    filter_cracks_and_keep_equal_no_crack(raw_folder_path, mask_folder_path)