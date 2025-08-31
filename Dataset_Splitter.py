import os
import random
import shutil

# === USER CONFIGURATION ===
images_folder = r"C:\Users\Nour\Desktop\Crack Segmentation\archive\crack_segmentation_dataset\images with padding"   # folder with JPG images
labels_folder = r"C:\Users\Nour\Desktop\Crack Segmentation\archive\crack_segmentation_dataset\txt"   # folder with TXT files
output_folder = r"C:\Users\Nour\Desktop\Crack Segmentation\TD"        # where split dataset will be saved

train_ratio = 0.8
val_ratio = 0.1
test_ratio = 0.1

# === CREATE OUTPUT FOLDERS ===
for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(output_folder, "images", split), exist_ok=True)
    os.makedirs(os.path.join(output_folder, "labels", split), exist_ok=True)

# === COLLECT IMAGE FILES ===
all_images = [f for f in os.listdir(images_folder) if f.lower().endswith(".jpg")]
all_images.sort()
random.shuffle(all_images)

# === SPLIT DATASET ===
n_total = len(all_images)
n_train = int(n_total * train_ratio)
n_val = int(n_total * val_ratio)
n_test = n_total - n_train - n_val

splits = {
    "train": all_images[:n_train],
    "val": all_images[n_train:n_train+n_val],
    "test": all_images[n_train+n_val:]
}

# === COPY FILES TO SPLITS ===
for split, files in splits.items():
    for img_file in files:
        base_name, _ = os.path.splitext(img_file)
        label_file = base_name + ".txt"

        img_src = os.path.join(images_folder, img_file)
        lbl_src = os.path.join(labels_folder, label_file)

        img_dst = os.path.join(output_folder, "images", split, img_file)
        lbl_dst = os.path.join(output_folder, "labels", split, label_file)

        # copy image
        shutil.copy(img_src, img_dst)

        # copy label if it exists (empty file if not)
        if os.path.exists(lbl_src):
            shutil.copy(lbl_src, lbl_dst)
        else:
            open(lbl_dst, "w").close()  # create empty txt

    print(f"✅ {split}: {len(files)} images")

print("\n🎉 Dataset split complete! Saved to:", output_folder)