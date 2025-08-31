import os
import cv2
import numpy as np

# === USER CONFIGURATION ===
mask_folder = r"C:\Users\Nour\Desktop\Crack Segmentation\archive\crack_segmentation_dataset\masks with padding"   # folder containing black masks with white/gray cracks
output_txt_folder = r"C:\Users\Nour\Desktop\Crack Segmentation\archive\crack_segmentation_dataset\txt"    # where YOLO TXT files will be saved
class_id = 0                                                                 # class label for cracks

# Grayscale threshold range (tweak if needed)
lower_thresh = 150   # everything >= this is foreground
upper_thresh = 255   # pure white

# Ensure output folder exists
os.makedirs(output_txt_folder, exist_ok=True)

def mask_to_yolo(mask_path, txt_output_path, class_id=0):
    # Load mask in grayscale
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"❌ Could not read mask: {mask_path}")
        return

    h, w = mask.shape[:2]

    # Threshold for light-gray → white pixels
    binmask = cv2.inRange(mask, lower_thresh, upper_thresh)

    # Optional cleanup (remove tiny noise)
    # binmask = cv2.morphologyEx(binmask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8), iterations=1)

    # Find outer contours
    contours, _ = cv2.findContours(binmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    with open(txt_output_path, "w") as f:  # create/overwrite file
        if not contours:
            print(f"⚠️ Empty mask, wrote empty TXT: {txt_output_path}")
            return

        for cnt in contours:
            if len(cnt) < 3:
                continue

            # Optional: simplify polygon
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.002 * peri, True)  # tweak tolerance if polygons too jagged
            if len(approx) < 3:
                continue

            # Normalize coordinates to YOLO format
            coords = []
            for p in approx[:, 0, :]:
                x = min(max(p[0], 0), w - 1)
                y = min(max(p[1], 0), h - 1)
                coords.append(f"{x / w:.6f} {y / h:.6f}")

            f.write(f"{class_id} " + " ".join(coords) + "\n")

    print(f"✅ Converted: {mask_path} → {txt_output_path}")

# === Process all PNG masks ===
for fname in os.listdir(mask_folder):
    if fname.lower().endswith(".jpg"):
        mpath = os.path.join(mask_folder, fname)
        tpath = os.path.join(output_txt_folder, os.path.splitext(fname)[0] + ".txt")
        mask_to_yolo(mpath, tpath, class_id)

print("🎉 Conversion complete:", output_txt_folder)
