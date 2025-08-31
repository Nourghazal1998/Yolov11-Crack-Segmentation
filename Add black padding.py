import cv2
import os

# Input/output folders
images_folder = r"C:\Users\Nour\Desktop\Crack Segmentation\archive\crack_segmentation_dataset\images"   # folder containing original images
masks_folder = r"C:\Users\Nour\Desktop\Crack Segmentation\archive\crack_segmentation_dataset\masks"     # folder containing masks
output_images = r"C:\Users\Nour\Desktop\Crack Segmentation\Dataset\images with padding"
output_masks = r"C:\Users\Nour\Desktop\Crack Segmentation\Dataset\masks with padding"

# Create output directories
os.makedirs(output_images, exist_ok=True)
os.makedirs(output_masks, exist_ok=True)

TARGET_SIZE = 640

def pad_to_square_no_resize(img, target_size=640):
    h, w = img.shape[:2]

    # If image is larger than target, keep it as-is (or crop if you prefer)
    if h > target_size or w > target_size:
        print(f"⚠️ Skipping {w}x{h} image because it's larger than {target_size}x{target_size}")
        return img

    # Compute padding amounts
    top = (target_size - h) // 2
    bottom = target_size - h - top
    left = (target_size - w) // 2
    right = target_size - w - left

    # Add black padding
    result = cv2.copyMakeBorder(
        img,
        top=top,
        bottom=bottom,
        left=left,
        right=right,
        borderType=cv2.BORDER_CONSTANT,
        value=(0, 0, 0) if len(img.shape) == 3 else 0
    )
    return result

# Process all images
for filename in os.listdir(images_folder):
    if filename.lower().endswith((".png", ".jpg", ".jpeg")):
        image_path = os.path.join(images_folder, filename)
        mask_path = os.path.join(masks_folder, filename)  # same name assumption

        if not os.path.exists(mask_path):
            print(f"⚠️ Skipping {filename}, no matching mask found.")
            continue

        # Load image and mask
        img = cv2.imread(image_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # Pad both (without resizing)
        img_padded = pad_to_square_no_resize(img, TARGET_SIZE)
        mask_padded = pad_to_square_no_resize(mask, TARGET_SIZE)

        # Save
        cv2.imwrite(os.path.join(output_images, filename), img_padded)
        cv2.imwrite(os.path.join(output_masks, filename), mask_padded)

        print(f"✅ Padded {filename}")
