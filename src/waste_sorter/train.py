"""Fit B1 and M1 on the frozen four-material TrashNet split and score validation."""

import argparse
import copy
import json
import platform
import time
from collections.abc import Callable
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
import torchvision
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from waste_sorter.eda import file_sha256
from waste_sorter.model_evaluation import evaluate

WEIGHTS = MobileNet_V3_Small_Weights.IMAGENET1K_V1
IMAGE_SIZE = 160
SEED = 42


def load_manifest(manifest: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    frame = pd.read_csv(manifest)
    included = frame.loc[frame.split.isin(["train", "validation", "test"])]
    for column in ("pixel_sha256", "candidate_group"):
        if included[column].isna().any() or included.groupby(column).split.nunique().gt(1).any():
            raise ValueError(f"Missing keys or split overlap in {column}")
    selected = included.loc[included.split.isin(["train", "validation"])]
    if selected.target_label.isna().any() or selected.status.ne("ok").any():
        raise ValueError("Train and validation entries must be labeled and readable")
    selected = selected.drop_duplicates("pixel_sha256")
    train = selected.loc[selected.split.eq("train")]
    validation = selected.loc[selected.split.eq("validation")]
    classes = sorted(train.target_label.unique())
    if len(classes) < 2 or set(validation.target_label) != set(classes):
        raise ValueError("Train and validation must cover the same classes")
    return train, validation, classes


def image_dataset(archive: ZipFile, rows: pd.DataFrame, classes: list[str]) -> TensorDataset:
    # Keep resized pixels in uint8 so the full split fits comfortably in RAM.
    resize = transforms.Compose(
        [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.PILToTensor()]
    )
    images = []
    for member in rows.archive_member:
        with archive.open(member) as source, Image.open(source) as image:
            images.append(resize(ImageOps.exif_transpose(image).convert("RGB")))
    indices = {label: i for i, label in enumerate(classes)}
    targets = torch.tensor(rows.target_label.map(indices).to_numpy(), dtype=torch.long)
    return TensorDataset(torch.stack(images), targets)


def preprocessing() -> tuple[transforms.Compose, transforms.Compose]:
    preset = WEIGHTS.transforms()
    normalize = transforms.Compose(
        [transforms.ConvertImageDtype(torch.float32), transforms.Normalize(preset.mean, preset.std)]
    )
    train = transforms.Compose(
        [transforms.RandomHorizontalFlip(), transforms.ColorJitter(brightness=0.12, contrast=0.12)]
    )
    return normalize, train


@torch.inference_mode()
def outputs(
    model: nn.Module,
    loader: DataLoader,
    normalize: Callable[[torch.Tensor], torch.Tensor],
    device: str,
) -> np.ndarray:
    model.eval()
    batches = [model(normalize(images.to(device))).cpu().numpy() for images, _ in loader]
    return np.concatenate(batches)


def fine_tune(
    model: nn.Module,
    fit: DataLoader,
    validation: DataLoader,
    class_count: int,
    epochs: int,
    device: str,
) -> tuple[dict, list[dict]]:
    normalize, augment = preprocessing()
    counts = fit.dataset.tensors[1].bincount(minlength=class_count)
    weights = (counts.sum() / (class_count * counts.float())).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.features.parameters(), "lr": 0.0003},
            {"params": model.classifier.parameters(), "lr": 0.001},
        ],
        weight_decay=0.0001,
    )
    y_val = validation.dataset.tensors[1].numpy()
    history = []
    best_f1 = -1.0
    best_state = {}
    for epoch in range(1, epochs + 1):
        model.train()
        batch_losses = []
        for images, targets in fit:
            optimizer.zero_grad(set_to_none=True)
            images = normalize(augment(images.to(device)))
            loss = criterion(model(images), targets.to(device))
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())
        logits = outputs(model, validation, normalize, device)
        val_f1 = float(
            f1_score(y_val, logits.argmax(axis=1), labels=range(class_count), average="macro")
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss_mean_batch": float(np.mean(batch_losses)),
                "val_f1": val_f1,
            }
        )
        print(json.dumps(history[-1]), flush=True)
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return best_state, history


def run(
    archive_path: Path,
    sources_path: Path,
    manifest_path: Path,
    report: Path,
    artifacts: Path,
    *,
    epochs: int,
    batch_size: int,
    device: str,
    threads: int,
) -> dict:
    started = time.monotonic()
    torch.manual_seed(SEED)
    torch.set_num_threads(threads)
    expected_hash = json.loads(sources_path.read_text())["trashnet"]["sha256"]
    if file_sha256(archive_path) != expected_hash:
        raise ValueError("TrashNet archive checksum mismatch")
    train, validation, classes = load_manifest(manifest_path)
    with ZipFile(archive_path) as archive:
        train_data = image_dataset(archive, train, classes)
        validation_data = image_dataset(archive, validation, classes)
    train_eval = DataLoader(train_data, batch_size=batch_size)
    val_loader = DataLoader(validation_data, batch_size=batch_size)
    fit_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )

    model = mobilenet_v3_small(weights=WEIGHTS).to(device)
    encoder = nn.Sequential(model.features, model.avgpool, nn.Flatten(1))
    normalize, _ = preprocessing()
    baseline = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED),
    )
    baseline.fit(outputs(encoder, train_eval, normalize, device), train_data.tensors[1].numpy())
    b1_probs = baseline.predict_proba(outputs(encoder, val_loader, normalize, device))
    print("B1 validation predictions ready", flush=True)

    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(classes)).to(device)
    state, history = fine_tune(model, fit_loader, val_loader, len(classes), epochs, device)
    logits = outputs(model, val_loader, normalize, device)
    m1_probs = torch.from_numpy(logits).softmax(dim=1).numpy()
    probabilities = {"B1": b1_probs, "M1": m1_probs}
    metrics = evaluate(
        validation_data.tensors[1].numpy(),
        validation.candidate_group.to_numpy(),
        probabilities,
        classes,
        SEED,
    )
    metadata = {
        "architecture": "mobilenet_v3_small",
        "weights": WEIGHTS.name,
        "image_size": IMAGE_SIZE,
        "classes": classes,
        "archive_sha256": expected_hash,
        "manifest_sha256": file_sha256(manifest_path),
        "seed": SEED,
    }
    metrics.update(
        {
            "configuration": metadata
            | {"epochs": epochs, "batch_size": batch_size, "threads": threads},
            "train_images": len(train),
            "train_groups": int(train.candidate_group.nunique()),
            "device": device,
            "test_evaluated": False,
            "environment": {
                "python": platform.python_version(),
                "machine": platform.machine(),
                "torch": str(torch.__version__),
                "torchvision": torchvision.__version__,
                "scikit_learn": sklearn.__version__,
                "numpy": np.__version__,
            },
            "best_epoch": max(history, key=lambda row: row["val_f1"])["epoch"],
            "history": history,
        }
    )
    artifacts.mkdir(parents=True, exist_ok=True)
    joblib.dump({"metadata": metadata, "classifier": baseline}, artifacts / "b1.joblib")
    torch.save(
        {"metadata": metadata, "state_dict": {key: value.cpu() for key, value in state.items()}},
        artifacts / "m1.pt",
    )
    predictions = validation[["image_id", "candidate_group", "source_label", "target_label"]].copy()
    for name, probs in probabilities.items():
        predictions[name] = np.asarray(classes)[probs.argmax(axis=1)]
        for index, label in enumerate(classes):
            predictions[f"{name}_p_{label}"] = probs[:, index]
    report.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(report / "validation_predictions.csv", index=False, float_format="%.8f")
    metrics["elapsed_seconds"] = round(time.monotonic() - started, 1)
    (report / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/trashnet-resized.zip"))
    parser.add_argument("--sources", type=Path, default=Path("configs/data_sources.json"))
    parser.add_argument("--manifest", type=Path, default=Path("reports/eda/trashnet_manifest.csv"))
    parser.add_argument("--report", type=Path, default=Path("reports/hw3"))
    parser.add_argument("--artifacts", type=Path, default=Path("models/hw3"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2 or args.threads < 1:
        parser.error("Use positive epochs and threads, and a batch size of at least two")
    metrics = run(
        args.archive,
        args.sources,
        args.manifest,
        args.report,
        args.artifacts,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=args.device,
        threads=args.threads,
    )
    print(json.dumps({name: row["macro_f1"] for name, row in metrics["models"].items()}))


if __name__ == "__main__":
    main()
