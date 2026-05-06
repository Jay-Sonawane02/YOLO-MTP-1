# Tomato Ripeness Classification with YOLO

This project trains a YOLO classification model to predict three tomato ripeness classes:

- `ripe`
- `unripe`
- `overripe`

## 1. Install dependencies

```powershell
pip install ultralytics
```

If you want GPU training, make sure your PyTorch installation matches your CUDA setup.

## 2. Prepare your dataset

The training script supports either of these dataset layouts.

### Option A: only class folders

```text
your_dataset/
  ripe/
  unripe/
  overripe/
```

In this case, the script will split the images automatically into `train`, `val`, and `test`.

### Option B: already split

```text
your_dataset/
  train/
    ripe/
    unripe/
    overripe/
  val/
    ripe/
    unripe/
    overripe/
  test/
    ripe/
    unripe/
    overripe/
```

## 3. Train the model

Example command:

```powershell
python train_yolo_cls.py --source "D:\path\to\your_dataset" --epochs 50 --imgsz 224 --batch 16
```

Useful options:

- `--model yolo11n-cls.pt` for a lightweight model
- `--model yolo11s-cls.pt` for a stronger but heavier model
- `--train-ratio 0.7 --val-ratio 0.2` to control splitting
- `--copy` if you prefer copying files instead of hard-linking them

## 4. Output

The script creates:

- `prepared_dataset/` with `train`, `val`, and `test`
- `runs/tomato_yolo_cls/exp/` with training results and model weights

The best model is usually saved at:

```text
runs/tomato_yolo_cls/exp/weights/best.pt
```

## 5. Notes

- This is YOLO image classification, not object detection.
- For ripeness grading of one tomato per image, classification is usually the right first step.
- If later you want to detect multiple tomatoes in one image, then we should switch to YOLO object detection with bounding-box annotations.

## 6. Using SAM 2 to auto-create YOLO boxes

If you want detection labels without drawing boxes manually, you can use SAM 2 to generate a tomato mask and convert that mask into a YOLO bounding box.

This project includes:

- [generate_yolo_boxes_with_sam2.py](D:\MTP\YOLO + SAM\generate_yolo_boxes_with_sam2.py)

It expects your current dataset layout:

```text
dataset/
  train/
    ripe/
    unripe/
    overripe/
  val/
    ripe/
    unripe/
    overripe/
  test/
    ripe/
    unripe/
    overripe/
```

The class label comes from the folder name, and SAM 2 is used only to find the tomato region.

### Important limitation

This works best when each image has one clear tomato and a simple background. SAM 2 can segment many objects, so the script uses heuristics to choose the most likely tomato mask. You should still review the generated labels before training a final detector.

### SAM 2 setup

Use the official SAM 2 repository from Meta:

- [facebookresearch/sam2](https://github.com/facebookresearch/sam2)

The official repository shows image prediction with `build_sam2` and `SAM2ImagePredictor`, and also provides automatic mask generation examples in its notebooks. As of the current docs, Meta recommends Python 3.10+ and PyTorch 2.5.1+.

### Example generation command

```powershell
python generate_yolo_boxes_with_sam2.py `
  --source "D:\path\to\dataset" `
  --output "D:\path\to\tomato_yolo_det" `
  --sam2-checkpoint "D:\path\to\sam2.1_hiera_tiny.pt" `
  --sam2-config "configs/sam2.1/sam2.1_hiera_t.yaml"
```

This creates:

- `images/train`, `images/val`, `images/test`
- `labels/train`, `labels/val`, `labels/test`
- `data.yaml`

### Train YOLO detection after label generation

Once the YOLO detection dataset is generated, train with Ultralytics:

```powershell
yolo detect train data="D:\path\to\tomato_yolo_det\data.yaml" model=yolo11n.pt epochs=50 imgsz=640
```

## 7. Remove background with SAM 2

If many images have distorted or noisy backgrounds, you can create a cleaner version of the same dataset before training.

This project includes:

- [remove_background_with_sam2.py](D:\MTP\YOLO + SAM\remove_background_with_sam2.py)

It preserves the same structure:

```text
output_dataset/
  train/
    ripe/
    unripe/
    overripe/
  val/
    ripe/
    unripe/
    overripe/
  test/
    ripe/
    unripe/
    overripe/
```

### Example command

```powershell
python remove_background_with_sam2.py `
  --source "D:\path\to\dataset" `
  --output "D:\path\to\tomato_plain_bg" `
  --sam2-checkpoint "D:\path\to\sam2.1_hiera_tiny.pt" `
  --sam2-config "configs/sam2.1/sam2.1_hiera_t.yaml" `
  --background white
```

Background options:

- `white`
- `black`
- `transparent`

### Recommended workflow

For your case, a good order is:

1. Create a plain-background dataset with `remove_background_with_sam2.py`
2. Train YOLO classification on that cleaned dataset with `train_yolo_cls.py`
3. If you later need object detection, generate YOLO boxes with `generate_yolo_boxes_with_sam2.py`
