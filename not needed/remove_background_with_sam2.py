import argparse
from pathlib import Path

import numpy as np
from PIL import Image


CLASS_NAMES = ("ripe", "unripe", "overripe")
SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Remove tomato image backgrounds with SAM 2 while preserving the dataset folder structure."
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Dataset root with train/val/test and ripe/unripe/overripe subfolders.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("tomato_plain_bg"),
        help="Output dataset root for background-removed images.",
    )
    parser.add_argument(
        "--sam2-checkpoint",
        type=Path,
        required=True,
        help="Path to the SAM 2 checkpoint file.",
    )
    parser.add_argument(
        "--sam2-config",
        type=str,
        required=True,
        help="SAM 2 config path, for example configs/sam2.1/sam2.1_hiera_t.yaml",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Inference device for SAM 2, for example cuda or cpu.",
    )
    parser.add_argument(
        "--background",
        type=str,
        default="white",
        choices=("white", "black", "transparent"),
        help="Background type for the output images.",
    )
    parser.add_argument(
        "--min-area-ratio",
        type=float,
        default=0.01,
        help="Ignore masks smaller than this fraction of the image area.",
    )
    parser.add_argument(
        "--max-area-ratio",
        type=float,
        default=0.9,
        help="Ignore masks larger than this fraction of the image area.",
    )
    parser.add_argument(
        "--border-margin",
        type=int,
        default=4,
        help="Reject masks touching the image border within this many pixels.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional limit for quick testing.",
    )
    return parser.parse_args()


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES


def ensure_source_layout(source: Path):
    for split in SPLITS:
        split_dir = source / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing split folder: {split_dir}")
        for class_name in CLASS_NAMES:
            class_dir = split_dir / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"Missing class folder: {class_dir}")


def prepare_output_dirs(output: Path):
    for split in SPLITS:
        for class_name in CLASS_NAMES:
            (output / split / class_name).mkdir(parents=True, exist_ok=True)


def load_sam2_generator(checkpoint: Path, config: str, device: str):
    import torch
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2

    model = build_sam2(config, str(checkpoint), device=device)
    generator = SAM2AutomaticMaskGenerator(
        model,
        points_per_side=32,
        pred_iou_thresh=0.7,
        stability_score_thresh=0.92,
        # Avoid SAM2's crop-based path here; it can emit malformed crop box
        # tensors on some images/environments and crash inside torchvision box_area.
        crop_n_layers=0,
        min_mask_region_area=200,
    )
    autocast_enabled = device.startswith("cuda")
    return generator, torch, autocast_enabled


def touches_border(mask: np.ndarray, margin: int) -> bool:
    if margin <= 0:
        return False
    h, w = mask.shape
    return (
        mask[:margin, :].any()
        or mask[h - margin :, :].any()
        or mask[:, :margin].any()
        or mask[:, w - margin :].any()
    )


def mask_to_bbox(mask: np.ndarray):
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()
    return int(x1), int(y1), int(x2), int(y2)


def score_mask(mask_info: dict, image_shape, min_area_ratio: float, max_area_ratio: float, border_margin: int):
    mask = mask_info["segmentation"].astype(bool)
    h, w = image_shape[:2]
    image_area = h * w
    area = int(mask.sum())
    area_ratio = area / float(image_area)

    if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
        return None
    if touches_border(mask, border_margin):
        return None

    bbox = mask_to_bbox(mask)
    if bbox is None:
        return None

    x1, y1, x2, y2 = bbox
    box_area = max(1, (x2 - x1 + 1) * (y2 - y1 + 1))
    fill_ratio = area / float(box_area)
    center_x = (x1 + x2) / 2.0 / w
    center_y = (y1 + y2) / 2.0 / h
    center_distance = abs(center_x - 0.5) + abs(center_y - 0.5)

    score = (2.0 * area_ratio) + fill_ratio - center_distance
    return score, mask


def choose_best_mask(masks, image_shape, min_area_ratio, max_area_ratio, border_margin):
    best = None
    for mask_info in masks:
        scored = score_mask(
            mask_info,
            image_shape=image_shape,
            min_area_ratio=min_area_ratio,
            max_area_ratio=max_area_ratio,
            border_margin=border_margin,
        )
        if scored is None:
            continue
        score, mask = scored
        if best is None or score > best[0]:
            best = (score, mask)
    return None if best is None else best[1]


def compose_output(image: np.ndarray, mask: np.ndarray, background: str) -> Image.Image:
    if background == "transparent":
        rgba = np.zeros((image.shape[0], image.shape[1], 4), dtype=np.uint8)
        rgba[..., :3] = image
        rgba[..., 3] = (mask.astype(np.uint8) * 255)
        return Image.fromarray(rgba, mode="RGBA")

    bg_value = 255 if background == "white" else 0
    output = np.full_like(image, fill_value=bg_value)
    output[mask] = image[mask]
    return Image.fromarray(output, mode="RGB")


def output_path_for(input_path: Path, source_root: Path, output_root: Path, background: str) -> Path:
    relative = input_path.relative_to(source_root)
    if background == "transparent":
        return output_root / relative.with_suffix(".png")
    return output_root / relative.with_suffix(".jpg")


def main():
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()

    ensure_source_layout(source)
    prepare_output_dirs(output)

    try:
        generator, torch, autocast_enabled = load_sam2_generator(
            args.sam2_checkpoint.resolve(), args.sam2_config, args.device
        )
    except ImportError as exc:
        raise ImportError(
            "SAM 2 is not installed. Install the official repository first: "
            "https://github.com/facebookresearch/sam2"
        ) from exc

    processed = 0
    written = 0
    skipped = 0

    for split in SPLITS:
        for class_name in CLASS_NAMES:
            class_dir = source / split / class_name
            image_paths = sorted([p for p in class_dir.iterdir() if is_image_file(p)])

            for image_path in image_paths:
                if args.max_images is not None and processed >= args.max_images:
                    break

                processed += 1
                image = np.array(Image.open(image_path).convert("RGB"))

                with torch.inference_mode():
                    if autocast_enabled:
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            masks = generator.generate(image)
                    else:
                        masks = generator.generate(image)

                best_mask = choose_best_mask(
                    masks,
                    image_shape=image.shape,
                    min_area_ratio=args.min_area_ratio,
                    max_area_ratio=args.max_area_ratio,
                    border_margin=args.border_margin,
                )

                if best_mask is None:
                    skipped += 1
                    print(f"Skipped (no suitable mask): {image_path}")
                    continue

                output_image = compose_output(image, best_mask, args.background)
                destination = output_path_for(image_path, source, output, args.background)
                destination.parent.mkdir(parents=True, exist_ok=True)

                if args.background == "transparent":
                    output_image.save(destination)
                else:
                    output_image.save(destination, quality=95)

                written += 1
                print(f"Saved: {destination}")

            if args.max_images is not None and processed >= args.max_images:
                break
        if args.max_images is not None and processed >= args.max_images:
            break

    print("\nFinished background removal with SAM 2.")
    print(f"Processed: {processed}")
    print(f"Saved:     {written}")
    print(f"Skipped:   {skipped}")
    print(f"Output:    {output}")


if __name__ == "__main__":
    main()
