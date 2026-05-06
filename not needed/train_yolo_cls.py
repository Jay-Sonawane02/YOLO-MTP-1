import argparse
import random
import shutil
from pathlib import Path


CLASS_NAMES = ["ripe", "unripe", "overripe"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a YOLO classification model for tomato ripeness."
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to the dataset. Supports either class folders or train/val/test folders.",
    )
    parser.add_argument(
        "--prepared-dir",
        type=Path,
        default=Path("prepared_dataset"),
        help="Where the train/val/test dataset should be created or reused.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n-cls.pt",
        help="Ultralytics classification model checkpoint.",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=224, help="Input image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--workers", type=int, default=4, help="Dataloader workers.")
    parser.add_argument("--device", type=str, default=None, help="cuda device or cpu.")
    parser.add_argument(
        "--project",
        type=str,
        default="runs/tomato_yolo_cls",
        help="Ultralytics project directory.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="exp",
        help="Ultralytics run name.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.7,
        help="Training split ratio when the source is not already split.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Validation split ratio when the source is not already split.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splitting.",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy images instead of creating hard links.",
    )
    return parser.parse_args()


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES


def find_classes(root: Path):
    available = [name for name in CLASS_NAMES if (root / name).is_dir()]
    if not available:
        raise FileNotFoundError(
            f"No class folders found in {root}. Expected folders: {', '.join(CLASS_NAMES)}"
        )
    missing = [name for name in CLASS_NAMES if name not in available]
    if missing:
        raise FileNotFoundError(
            f"Missing class folders in {root}: {', '.join(missing)}"
        )
    return available


def dataset_is_pre_split(source: Path) -> bool:
    split_dirs = [source / split for split in ("train", "val", "test")]
    return any(split.exists() for split in split_dirs)


def collect_images(class_dir: Path):
    return sorted([path for path in class_dir.iterdir() if is_image_file(path)])


def reset_prepared_dir(prepared_dir: Path):
    if prepared_dir.exists():
        shutil.rmtree(prepared_dir)
    prepared_dir.mkdir(parents=True, exist_ok=True)


def link_or_copy_file(src: Path, dst: Path, copy_files: bool):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if copy_files:
        shutil.copy2(src, dst)
        return
    try:
        dst.hardlink_to(src)
    except OSError:
        shutil.copy2(src, dst)


def prepare_from_presplit(source: Path, prepared_dir: Path, copy_files: bool):
    reset_prepared_dir(prepared_dir)
    for split in ("train", "val", "test"):
        split_dir = source / split
        if not split_dir.exists():
            continue
        find_classes(split_dir)
        for class_name in CLASS_NAMES:
            for image_path in collect_images(split_dir / class_name):
                target = prepared_dir / split / class_name / image_path.name
                link_or_copy_file(image_path, target, copy_files)


def split_counts(total: int, train_ratio: float, val_ratio: float):
    train_count = int(total * train_ratio)
    val_count = int(total * val_ratio)
    test_count = total - train_count - val_count

    if train_count == 0 or val_count == 0 or test_count == 0:
        raise ValueError(
            "Split produced an empty set. Reduce ratios or add more images per class."
        )
    return train_count, val_count


def prepare_from_class_dirs(
    source: Path,
    prepared_dir: Path,
    train_ratio: float,
    val_ratio: float,
    seed: int,
    copy_files: bool,
):
    if train_ratio <= 0 or val_ratio <= 0 or train_ratio + val_ratio >= 1:
        raise ValueError("Use split ratios where train > 0, val > 0 and train + val < 1.")

    reset_prepared_dir(prepared_dir)
    random.seed(seed)

    find_classes(source)
    for class_name in CLASS_NAMES:
        images = collect_images(source / class_name)
        if len(images) < 3:
            raise ValueError(
                f"Class '{class_name}' must contain at least 3 images for train/val/test splitting."
            )

        random.shuffle(images)
        train_count, val_count = split_counts(len(images), train_ratio, val_ratio)

        train_images = images[:train_count]
        val_images = images[train_count : train_count + val_count]
        test_images = images[train_count + val_count :]

        for split_name, split_images in (
            ("train", train_images),
            ("val", val_images),
            ("test", test_images),
        ):
            for image_path in split_images:
                target = prepared_dir / split_name / class_name / image_path.name
                link_or_copy_file(image_path, target, copy_files)


def print_dataset_summary(prepared_dir: Path):
    print("\nDataset summary")
    for split in ("train", "val", "test"):
        split_dir = prepared_dir / split
        if not split_dir.exists():
            continue
        counts = {}
        for class_name in CLASS_NAMES:
            class_dir = split_dir / class_name
            counts[class_name] = len(collect_images(class_dir)) if class_dir.exists() else 0
        print(f"{split}: {counts}")


def main():
    args = parse_args()

    source = args.source.resolve()
    prepared_dir = args.prepared_dir.resolve()

    if not source.exists():
        raise FileNotFoundError(f"Dataset path not found: {source}")

    if dataset_is_pre_split(source):
        prepare_from_presplit(source, prepared_dir, args.copy)
    else:
        prepare_from_class_dirs(
            source=source,
            prepared_dir=prepared_dir,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.seed,
            copy_files=args.copy,
        )

    print_dataset_summary(prepared_dir)

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "Ultralytics is not installed. Install it with: pip install ultralytics"
        ) from exc

    model = YOLO(args.model)
    results = model.train(
        data=str(prepared_dir),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        project=args.project,
        name=args.name,
        device=args.device,
    )

    print("\nTraining finished.")
    print(f"Results directory: {Path(results.save_dir).resolve()}")


if __name__ == "__main__":
    main()
