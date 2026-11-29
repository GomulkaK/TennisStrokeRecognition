import argparse
import csv
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader, Dataset


# ============================================================
# CONSTANTS - original InceptionV3-LSTM / Xception-LSTM setup
# ============================================================
NUM_CLASSES = 12
NUM_FRAMES = 100
FEATURE_DIM = 2048
HIDDEN_SIZE = 90
NUM_LAYERS = 3
BATCH_SIZE = 50
MAX_EPOCHS = 350
LEARNING_RATE = 0.001
L2_LAMBDA = 0.003
RANDOM_SEED = 42
NUM_WORKERS = 0
BACKBONES = ("inception_v3", "xception")
REPO_ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train an InceptionV3-LSTM or Xception-LSTM classifier."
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
    parser.add_argument("--outputs-root", type=Path, default=REPO_ROOT / "outputs")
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


def resolve_output_dir(args) -> Path:
    output_dir = args.outputs_root / f"{args.backbone}_lstm" / args.protocol / args.split_mode
    if args.fold:
        output_dir = output_dir / args.fold
    return output_dir


# ============================================================
# REPRODUCIBILITY
# ============================================================
def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# CSV / PATH / CACHE HELPERS
# ============================================================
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
            raw_path = row[0].strip()
            try:
                class_id = int(row[1].strip())
            except ValueError as exc:
                raise ValueError(
                    f"class_id is not an integer in {csv_path}, line {line_number}: {row}"
                ) from exc
            if not raw_path:
                raise ValueError(f"Empty path in {csv_path}, line {line_number}")
            if not 0 <= class_id < NUM_CLASSES:
                raise ValueError(
                    f"class_id={class_id} outside 0..{NUM_CLASSES - 1} in "
                    f"{csv_path}, line {line_number}"
                )
            samples.append((raw_path, class_id))
    return samples


def resolve_video_path(raw_path: str, video_root: Path) -> Path:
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


def get_cache_path(raw_path: str, video_root: Path, feature_dir: Path) -> Path:
    video_path = resolve_video_path(raw_path, video_root)
    key = cache_key_from_resolved(video_path, video_root)
    return feature_dir / key[:2] / f"{key}.npz"


# ============================================================
# DATASET
# ============================================================
class CNNFeatureDataset(Dataset):
    def __init__(self, samples, split_name, video_root, feature_dir, backbone):
        self.samples = samples
        self.split_name = split_name
        self.cache_paths = []

        print(f"Checking cached {backbone} features for {split_name}: {len(samples)} videos")
        missing = []
        for raw_path, _ in samples:
            cache_path = get_cache_path(raw_path, video_root, feature_dir)
            if not cache_path.is_file():
                missing.append((raw_path, str(cache_path)))
            self.cache_paths.append(cache_path)

        if missing:
            preview = "\n".join(f"{raw} -> {cache}" for raw, cache in missing[:10])
            raise FileNotFoundError(
                f"Missing {len(missing)} feature files for {split_name}. "
                f"Run extract_cnn_features.py --backbone {backbone} first. "
                "First missing entries:\n" + preview
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        _, class_id = self.samples[index]
        cache_path = self.cache_paths[index]
        with np.load(cache_path, allow_pickle=False) as data:
            features = data["features"]
            length = int(data["length"])

        if features.shape != (NUM_FRAMES, FEATURE_DIM):
            raise ValueError(
                f"Wrong feature shape in {cache_path}: {features.shape}; "
                f"expected {(NUM_FRAMES, FEATURE_DIM)}"
            )
        if not 1 <= length <= NUM_FRAMES:
            raise ValueError(f"Invalid frame count {length} in {cache_path}")

        # Cache is float16 to reduce disk use; model input is float32.
        features = torch.from_numpy(features.astype(np.float32, copy=False))
        label = torch.tensor(class_id, dtype=torch.long)
        return features, label


# ============================================================
# MODEL: 2048-D CNN features -> linear projection -> 3-layer LSTM
# ============================================================
class CNNLSTM(nn.Module):
    def __init__(self, feature_dim=FEATURE_DIM, hidden_size=HIDDEN_SIZE,
                 num_layers=NUM_LAYERS, num_classes=NUM_CLASSES):
        super().__init__()
        self.input_projection = nn.Linear(feature_dim, hidden_size)
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=0.0,
        )
        self.classifier = nn.Linear(hidden_size, num_classes)
        self._initialize_forget_bias()

    def _initialize_forget_bias(self):
        # Preserve the TensorFlow BasicLSTMCell forget_bias=3 initialization.
        # PyTorch gate order is input, forget, cell, output.
        with torch.no_grad():
            for layer in range(NUM_LAYERS):
                bias_ih = getattr(self.lstm, f"bias_ih_l{layer}")
                bias_hh = getattr(self.lstm, f"bias_hh_l{layer}")
                bias_ih.zero_()
                bias_hh.zero_()
                bias_ih[HIDDEN_SIZE:2 * HIDDEN_SIZE].fill_(3.0)

    def forward(self, features):
        x = self.input_projection(features)
        sequence_output, _ = self.lstm(x)
        last_output = sequence_output[:, -1, :]
        return self.classifier(last_output)


def l2_regularization(model):
    # Equivalent to TensorFlow tf.nn.l2_loss: 0.5 * sum(parameter ** 2).
    penalty = torch.zeros((), device=next(model.parameters()).device)
    for parameter in model.parameters():
        if parameter.requires_grad:
            penalty = penalty + 0.5 * torch.sum(parameter.pow(2))
    return penalty


# ============================================================
# TRAIN / EVALUATION
# ============================================================
def run_train_epoch(model, loader, criterion, optimizer, device, global_step):
    model.train()
    total_loss = 0.0
    total_ce = 0.0
    all_labels = []
    all_predictions = []

    for features, labels in loader:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(features)
        ce_loss = criterion(logits, labels)
        l2_loss = L2_LAMBDA * l2_regularization(model)
        loss = ce_loss + l2_loss
        loss.backward()
        optimizer.step()
        global_step += 1

        total_loss += float(loss.detach().item())
        total_ce += float(ce_loss.detach().item())
        all_labels.extend(labels.detach().cpu().numpy())
        all_predictions.extend(logits.argmax(dim=1).detach().cpu().numpy())

    return {
        "loss_total": total_loss / max(1, len(loader)),
        "loss_ce": total_ce / max(1, len(loader)),
        "accuracy": accuracy_score(all_labels, all_predictions),
        "macro_f1": f1_score(all_labels, all_predictions, average="macro", zero_division=0),
        "global_step": global_step,
    }


@torch.inference_mode()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_labels = []
    all_predictions = []

    for features, labels in loader:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(features)
        loss = criterion(logits, labels)
        total_loss += float(loss.item())
        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(logits.argmax(dim=1).cpu().numpy())

    return {
        "loss": total_loss / max(1, len(loader)),
        "accuracy": accuracy_score(all_labels, all_predictions),
        "macro_f1": f1_score(all_labels, all_predictions, average="macro", zero_division=0),
        "labels": np.asarray(all_labels),
        "predictions": np.asarray(all_predictions),
    }


def print_distribution(samples, name):
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for _, label in samples:
        counts[label] += 1
    print(f"\n{name} class distribution:")
    for class_id, count in enumerate(counts):
        pct = 100.0 * count / len(samples) if samples else 0.0
        print(f"  Class {class_id:2d}: {count:4d} ({pct:5.2f}%)")


def main():
    args = parse_args()
    set_seed(RANDOM_SEED)

    video_root = args.video_root.resolve()
    split_dir = resolve_split_dir(args).resolve()
    feature_dir = (args.features_root / args.backbone).resolve()
    output_dir = resolve_output_dir(args).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_csv = split_dir / "train.csv"
    val_csv = split_dir / "val.csv"
    test_csv = split_dir / "test.csv"

    print("=" * 72)
    print(f"{args.backbone.upper()} + 3-LAYER LSTM - THETIS")
    print("=" * 72)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Video root:   {video_root}")
    print(f"Split dir:    {split_dir}")
    print(f"Feature dir:  {feature_dir}")
    print(f"Output dir:   {output_dir}")

    train_samples = load_split_csv(train_csv)
    val_samples = load_split_csv(val_csv)
    test_samples = load_split_csv(test_csv)

    print(
        f"\nTrain: {len(train_samples)} | Val: {len(val_samples)} | "
        f"Test: {len(test_samples)}"
    )
    print_distribution(train_samples, "TRAIN")
    print_distribution(val_samples, "VALIDATION")
    print_distribution(test_samples, "TEST")

    train_dataset = CNNFeatureDataset(
        train_samples, "TRAIN", video_root, feature_dir, args.backbone
    )
    val_dataset = CNNFeatureDataset(
        val_samples, "VALIDATION", video_root, feature_dir, args.backbone
    )
    test_dataset = CNNFeatureDataset(
        test_samples, "TEST", video_root, feature_dir, args.backbone
    )

    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        generator=generator,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )

    model = CNNLSTM().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_val_f1 = -1.0
    best_epoch = 0
    global_step = 0
    history = []
    best_model_path = output_dir / "best_model.pt"
    start_time = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.time()
        train_metrics = run_train_epoch(
            model, train_loader, criterion, optimizer, device, global_step
        )
        global_step = train_metrics["global_step"]
        val_metrics = evaluate(model, val_loader, criterion, device)
        epoch_seconds = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "train_loss_total": train_metrics["loss_total"],
            "train_loss_ce": train_metrics["loss_ce"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "learning_rate": current_lr,
            "global_step": global_step,
            "epoch_seconds": epoch_seconds,
        }
        history.append(row)

        print(
            f"\nEpoch [{epoch:03d}/{MAX_EPOCHS}] - "
            f"{epoch_seconds:.1f}s - LR {current_lr:.6g}"
        )
        print(
            f"Train | loss(total): {train_metrics['loss_total']:.4f} | "
            f"CE: {train_metrics['loss_ce']:.4f} | "
            f"Acc: {train_metrics['accuracy'] * 100:.2f}% | "
            f"Macro-F1: {train_metrics['macro_f1']:.4f}"
        )
        print(
            f"Val   | CE: {val_metrics['loss']:.4f} | "
            f"Acc: {val_metrics['accuracy'] * 100:.2f}% | "
            f"Macro-F1: {val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_macro_f1": best_val_f1,
                    "model_config": {
                        "feature_dim": FEATURE_DIM,
                        "projection_size": HIDDEN_SIZE,
                        "hidden_size": HIDDEN_SIZE,
                        "num_layers": NUM_LAYERS,
                        "num_classes": NUM_CLASSES,
                    },
                },
                best_model_path,
            )
            print(
                f"<-- New best checkpoint: "
                f"Validation Macro-F1={best_val_f1:.4f}"
            )

    history_path = output_dir / "training_log.csv"
    pd.DataFrame(history).to_csv(history_path, index=False)

    training_minutes = (time.time() - start_time) / 60.0
    print("\n" + "=" * 72)
    print("TRAINING FINISHED")
    print(f"Best epoch: {best_epoch}")
    print(f"Best Validation Macro-F1: {best_val_f1:.4f}")
    print(f"Training time: {training_minutes:.2f} min")

    # Evaluate the test set once, using the checkpoint selected on validation.
    checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(model, test_loader, criterion, device)
    y_true = test_metrics["labels"]
    y_pred = test_metrics["predictions"]

    print("\n" + "=" * 72)
    print("TEST RESULTS")
    print(f"Test loss: {test_metrics['loss']:.4f}")
    print(f"Test accuracy: {test_metrics['accuracy'] * 100:.2f}%")
    print(f"Test Macro-F1: {test_metrics['macro_f1']:.4f}")

    report_text = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        zero_division=0,
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        output_dict=True,
        zero_division=0,
    )
    print("\nClassification report:")
    print(report_text)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    per_class_accuracy = {}
    print("\nPer-class accuracy:")
    print("-" * 65)
    print(f"{'Class':<12}{'Accuracy':>14}{'Correct':>14}{'Total':>14}")
    print("-" * 65)
    for class_id in range(NUM_CLASSES):
        total = int(cm[class_id].sum())
        correct = int(cm[class_id, class_id])
        class_accuracy = correct / total if total > 0 else 0.0
        per_class_accuracy[str(class_id)] = {
            "accuracy": float(class_accuracy),
            "correct": correct,
            "total": total,
        }
        report_dict[str(class_id)]["accuracy"] = float(class_accuracy)
        print(
            f"{class_id:<12}{class_accuracy * 100:>13.2f}%"
            f"{correct:>14}{total:>14}"
        )
    print("-" * 65)

    cm_df = pd.DataFrame(
        cm,
        index=[f"true_{i}" for i in range(NUM_CLASSES)],
        columns=[f"pred_{i}" for i in range(NUM_CLASSES)],
    )
    cm_path = output_dir / "confusion_matrix.csv"
    cm_df.to_csv(cm_path)

    report_path = output_dir / "classification_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2, ensure_ascii=False)

    metrics = {
        "model": (
            f"{args.backbone} features + linear projection + "
            "3-layer unidirectional LSTM"
        ),
        "best_epoch": int(best_epoch),
        "best_validation_macro_f1": float(best_val_f1),
        "test_loss": float(test_metrics["loss"]),
        "test_accuracy": float(test_metrics["accuracy"]),
        "test_macro_f1": float(test_metrics["macro_f1"]),
        "test_per_class_accuracy": per_class_accuracy,
        "training_time_minutes": float(training_minutes),
        "num_frames": NUM_FRAMES,
        "feature_dim": FEATURE_DIM,
        "projection_size": HIDDEN_SIZE,
        "hidden_size": HIDDEN_SIZE,
        "num_lstm_layers": NUM_LAYERS,
        "batch_size": BATCH_SIZE,
        "learning_rate_initial": LEARNING_RATE,
        "l2_lambda": L2_LAMBDA,
        "max_epochs": MAX_EPOCHS,
        "selection_metric": "validation macro-F1 (adaptation for balanced 12-class comparison)",
        "protocol": args.protocol,
        "split_mode": args.split_mode,
        "fold": args.fold,
        "split_directory": str(split_dir),
        "feature_directory": str(feature_dir),
    }
    if args.backbone == "inception_v3":
        metrics["paper_reference"] = "Mora and Knottenbelt, CVPR Workshops 2017"
    else:
        metrics["comparison_note"] = (
            "Xception backbone variant of the Inception-LSTM experiment; "
            "not a direct reproduction of the paper."
        )

    metrics_path = output_dir / "test_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("\nSaved files:")
    print(f"  Best model:            {best_model_path}")
    print(f"  Training log:          {history_path}")
    print(f"  Test metrics:          {metrics_path}")
    print(f"  Classification report: {report_path}")
    print(f"  Confusion matrix:      {cm_path}")
    print("Training and evaluation finished.")


if __name__ == "__main__":
    main()
