import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import Inception_V3_Weights, inception_v3


# ============================================================
# CONSTANTS
# ============================================================
NUM_CLASSES = 12
MAX_FRAMES = 100
FEATURE_DIM = 2048
FRAME_BATCH_SIZE = 16
SKIP_VALID_CACHE = True
BACKBONES = ("inception_v3", "xception")
REPO_ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract cached frame features using InceptionV3 or Xception."
    )
    parser.add_argument("--backbone", choices=BACKBONES, required=True)
    parser.add_argument(
        "--protocol",
        choices=("subject_independent", "subject_dependent"),
        default="subject_independent",
    )
    parser.add_argument(
        "--split-mode",
        choices=("single_split", "five_fold"),
        default="single_split",
    )
    parser.add_argument("--fold", choices=tuple(f"fold_{i}" for i in range(1, 6)))
    parser.add_argument("--video-root", type=Path, default=REPO_ROOT / "VIDEO_RGB")
    parser.add_argument("--splits-root", type=Path, default=REPO_ROOT / "splits")
    parser.add_argument("--features-root", type=Path, default=REPO_ROOT / "features")
    return parser.parse_args()


def resolve_split_dir(args) -> Path:
    if args.split_mode == "five_fold":
        if args.protocol != "subject_independent":
            raise ValueError("five_fold is available only for subject_independent splits.")
        if args.fold is None:
            raise ValueError("Specify --fold fold_1, fold_2, ..., or fold_5 for five_fold.")
        return args.splits_root / args.protocol / args.split_mode / args.fold
    if args.fold is not None:
        raise ValueError("--fold can be used only with --split-mode five_fold.")
    return args.splits_root / args.protocol / args.split_mode


def load_split_csv(csv_path: Path):
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    samples = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, delimiter="|")
        for line_number, row in enumerate(reader, start=1):
            if len(row) != 2:
                raise ValueError(
                    f"Bad CSV format in {csv_path}, line {line_number}: {row}. "
                    "Expected exactly video_path|class_id, without a header."
                )
            video_path = row[0].strip()
            try:
                class_id = int(row[1].strip())
            except ValueError as exc:
                raise ValueError(
                    f"class_id is not an integer in {csv_path}, line {line_number}: {row}"
                ) from exc
            if not video_path:
                raise ValueError(f"Empty path in {csv_path}, line {line_number}")
            if not 0 <= class_id < NUM_CLASSES:
                raise ValueError(
                    f"class_id={class_id} outside 0..{NUM_CLASSES - 1} in "
                    f"{csv_path}, line {line_number}"
                )
            samples.append((video_path, class_id))
    return samples


def resolve_video_path(raw_path: str, video_root: Path) -> Path:
    """Resolve absolute paths and paths saved with VIDEO_RGB-relative prefixes."""
    raw = str(raw_path).strip()
    direct = Path(raw)
    if direct.is_file():
        return direct.resolve()

    normalized = raw.replace("\\", "/")
    candidates = []
    lower = normalized.lower()
    marker = "video_rgb/"
    search_from = 0
    suffixes = []

    while True:
        pos = lower.find(marker, search_from)
        if pos < 0:
            break
        suffixes.append(normalized[pos + len(marker):])
        search_from = pos + len(marker)

    for suffix in suffixes:
        suffix_parts = [p for p in suffix.split("/") if p not in ("", ".")]
        if suffix_parts:
            candidates.append(video_root.joinpath(*suffix_parts))
            if suffix_parts[0].lower() == "video_rgb":
                candidates.append(video_root.joinpath(*suffix_parts[1:]))
            candidates.append(video_root / "VIDEO_RGB" / Path(*suffix_parts))

    parts = [p for p in normalized.split("/") if p not in ("", ".")]
    while parts and parts[0].lower() in {"tf", "data", "mnt"}:
        parts.pop(0)
    if parts and parts[0].lower() == "video_rgb":
        parts = parts[1:]
    if parts:
        candidates.append(video_root.joinpath(*parts))
    if len(parts) >= 2:
        candidates.append(video_root / parts[-2] / parts[-1])

    checked = set()
    for candidate in candidates:
        key = os.path.normcase(os.path.abspath(str(candidate)))
        if key in checked:
            continue
        checked.add(key)
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(
        f"Cannot resolve video path from CSV: {raw}\nVIDEO_ROOT: {video_root}"
    )


def cache_key_from_resolved(video_path: Path, video_root: Path) -> str:
    try:
        relative = video_path.resolve().relative_to(video_root.resolve())
        key_text = relative.as_posix().casefold()
    except ValueError:
        key_text = video_path.resolve().as_posix().casefold()
    return hashlib.sha1(key_text.encode("utf-8")).hexdigest()


def collect_unique_videos(csv_files, video_root):
    unique = {}
    for csv_path in csv_files:
        for raw_path, _ in load_split_csv(csv_path):
            resolved = resolve_video_path(raw_path, video_root)
            key = cache_key_from_resolved(resolved, video_root)
            unique[key] = resolved
    return unique


# ============================================================
# BACKBONE BUILDERS
# ============================================================
def build_inception(device):
    weights = Inception_V3_Weights.DEFAULT
    model = inception_v3(weights=weights)
    model.fc = nn.Identity()
    model.AuxLogits = None
    model.aux_logits = False
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model, weights.transforms()


def build_xception(device):
    try:
        import timm
        from timm.data import create_transform, resolve_model_data_config
    except ImportError as exc:
        raise ImportError(
            "Xception extraction requires timm. Install it with: pip install timm"
        ) from exc

    model = timm.create_model(
        "xception", pretrained=True, num_classes=0, global_pool="avg"
    )
    feature_dim = getattr(model, "num_features", None)
    if feature_dim != FEATURE_DIM:
        raise RuntimeError(
            f"Unexpected Xception feature dimension: {feature_dim}; "
            f"expected {FEATURE_DIM}. Check timm model/version."
        )
    data_config = resolve_model_data_config(model)
    transform = create_transform(**data_config, is_training=False)
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model, transform


def extract_video_features(video_path, model, transform, device, backbone):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV cannot open video: {video_path}")

    frame_tensors = []
    try:
        # Preserve the original procedure: first 100 consecutive decoded frames.
        for _ in range(MAX_FRAMES):
            ok, frame_bgr = capture.read()
            if not ok:
                break
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frame_tensors.append(transform(Image.fromarray(frame_rgb)))
    finally:
        capture.release()

    actual_length = len(frame_tensors)
    if actual_length == 0:
        raise RuntimeError(f"No readable frames in video: {video_path}")

    output = np.zeros((MAX_FRAMES, FEATURE_DIM), dtype=np.float16)
    with torch.inference_mode():
        for start in range(0, actual_length, FRAME_BATCH_SIZE):
            batch_tensors = frame_tensors[start:start + FRAME_BATCH_SIZE]
            batch = torch.stack(batch_tensors, dim=0).to(device, non_blocking=True)

            if device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    features = model(batch)
            else:
                features = model(batch)

            if features.ndim != 2 or features.shape[1] != FEATURE_DIM:
                raise RuntimeError(
                    f"Unexpected {backbone} output shape {tuple(features.shape)}; "
                    f"expected [batch, {FEATURE_DIM}]"
                )
            features = features.float().cpu().numpy()
            end = start + len(batch_tensors)
            output[start:end] = features.astype(np.float16)

    return output, actual_length


def cache_is_valid(cache_path: Path) -> bool:
    if not cache_path.is_file():
        return False
    try:
        with np.load(cache_path, allow_pickle=False) as data:
            features = data["features"]
            length = int(data["length"])
            return (
                features.shape == (MAX_FRAMES, FEATURE_DIM)
                and 1 <= length <= MAX_FRAMES
            )
    except Exception:
        return False


def main():
    args = parse_args()
    video_root = args.video_root.resolve()
    split_dir = resolve_split_dir(args).resolve()
    feature_dir = (args.features_root / args.backbone).resolve()
    csv_files = [split_dir / name for name in ("train.csv", "val.csv", "test.csv")]

    for csv_path in csv_files:
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing split CSV: {csv_path}")
    if not video_root.is_dir():
        raise FileNotFoundError(f"Video directory not found: {video_root}")

    feature_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 72)
    print(f"{args.backbone.upper()} FEATURE EXTRACTION - THETIS")
    print("=" * 72)
    print(f"Videos:   {video_root}")
    print(f"Splits:   {split_dir}")
    print(f"Features: {feature_dir}")
    print(f"Frames per clip: first {MAX_FRAMES} consecutive frames")

    videos = collect_unique_videos(csv_files, video_root)
    print(f"Unique videos to process: {len(videos)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    if args.backbone == "inception_v3":
        model, transform = build_inception(device)
        backbone_description = "torchvision InceptionV3 ImageNet DEFAULT weights"
    else:
        model, transform = build_xception(device)
        backbone_description = "Xception ImageNet pretrained weights from timm"

    manifest = {
        "backbone": backbone_description,
        "protocol": args.protocol,
        "split_mode": args.split_mode,
        "fold": args.fold,
        "feature_dimension": FEATURE_DIM,
        "max_frames": MAX_FRAMES,
        "frame_selection": "first consecutive frames",
        "short_video_padding": "zero feature vectors",
        "video_count": len(videos),
        "success": [],
        "errors": [],
    }

    skipped = 0
    failed = 0
    for index, (key, video_path) in enumerate(videos.items(), start=1):
        cache_path = feature_dir / key[:2] / f"{key}.npz"
        cache_path.parent.mkdir(parents=True, exist_ok=True)

        if SKIP_VALID_CACHE and cache_is_valid(cache_path):
            skipped += 1
            if index % 25 == 0 or index == len(videos):
                print(
                    f"[{index}/{len(videos)}] cached={skipped}, "
                    f"new={len(manifest['success'])}, failed={failed}"
                )
            continue

        try:
            features, actual_length = extract_video_features(
                video_path, model, transform, device, args.backbone
            )
            temporary_path = cache_path.with_suffix(".tmp")
            with temporary_path.open("wb") as f:
                np.savez(
                    f,
                    features=features,
                    length=np.asarray(actual_length, dtype=np.int16),
                )
            temporary_path.replace(cache_path)
            manifest["success"].append(
                {
                    "video": str(video_path),
                    "cache": str(cache_path),
                    "valid_frames": actual_length,
                }
            )
        except Exception as exc:
            failed += 1
            manifest["errors"].append(
                {"video": str(video_path), "error": repr(exc)}
            )
            print(f"ERROR [{index}/{len(videos)}] {video_path}: {exc}")

        if index % 10 == 0 or index == len(videos):
            print(
                f"[{index}/{len(videos)}] cached={skipped}, "
                f"new={len(manifest['success'])}, failed={failed}"
            )

    manifest_dir = feature_dir / "_manifests" / args.protocol / args.split_mode
    if args.fold:
        manifest_dir = manifest_dir / args.fold
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / "feature_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 72)
    print("FEATURE EXTRACTION FINISHED")
    print(f"Total unique videos: {len(videos)}")
    print(f"Cached existing:     {skipped}")
    print(f"Newly extracted:     {len(manifest['success'])}")
    print(f"Failed:              {failed}")
    print(f"Manifest:            {manifest_path}")
    print("=" * 72)

    if failed:
        raise RuntimeError(
            f"Feature extraction had {failed} errors. "
            f"Fix them before training; see {manifest_path}."
        )


if __name__ == "__main__":
    cv2.setNumThreads(0)
    main()
