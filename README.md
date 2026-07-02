# YOLOv11 Crack Segmentation

Training and inference toolkit for crack instance segmentation using YOLOv11, built for high-resolution concrete inspection images.

## Scripts

| File | Purpose |
|---|---|
| `Yolov11Seg_BilderAugmentation_Risse_.ipynb` | Training notebook — fine-tunes YOLOv11 with augmentation on crack images |
| `predict.py` | Run inference on new images using a trained model |
| `Dataset_Splitter.py` | Split annotated dataset into train / val / test sets |
| `filter_and_split_0.5_cracks_0.5_no_cracks.py` | Balance dataset to 50% crack / 50% no-crack images |
| `Add black padding.py` | Pad images to uniform size without distorting aspect ratio |
| `black_masks_to_txt.py` | Convert binary segmentation masks to YOLO polygon label format |
| `visualize_yaml_txt_on_images.py` | Overlay YOLO annotations on images for dataset verification |

## Model

`yolo11n-seg.pt` — YOLOv11 nano segmentation base model (Ultralytics).

Fine-tuned weights are not included. Train using the notebook above.

## Usage

```bash
pip install ultralytics
python predict.py --model path/to/best.pt --source path/to/images
```

## Related

This segmentation model is used as the detection backbone in [crack-width-poc](https://github.com/Nourghazal1998/crack-width-poc) — an end-to-end crack width measurement system validated against manual ground truth (7.7% mean error).