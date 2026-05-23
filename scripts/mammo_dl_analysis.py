#!/usr/bin/env python3
"""
Mammogram deep learning analyzer.

Train and infer with a CNN model using PyTorch.

Usage examples:
  python scripts/mammo_dl_analysis.py --mode train --data-root "data/train" --output-dir "models" --epochs 10
  python scripts/mammo_dl_analysis.py --mode infer --infer-root "d:/fyp/01_Radiological_Images" --model-path "models/mammo_resnet18.pth" --output-dir "analysis_reports"
"""
import argparse
import csv
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import models, transforms
from torchvision.datasets import ImageFolder


SUPPORTED_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.tiff', '.tif')


class LabelDataset(Dataset):
    def __init__(self, samples: List[Tuple[str, int]], transform: transforms.Compose):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        image = Image.open(path).convert('L')
        image = self.transform(image)
        return image, label


def build_model(num_classes: int, backbone: str = 'resnet18') -> nn.Module:
    if backbone == 'resnet18':
        model = models.resnet18(weights=None)
    elif backbone == 'resnet34':
        model = models.resnet34(weights=None)
    else:
        raise ValueError(f'Unsupported backbone: {backbone}')

    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def default_transforms(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])


def collect_image_paths(root: Path) -> List[Path]:
    paths: List[Path] = []
    for path in root.rglob('*'):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            paths.append(path)
    return sorted(paths)


def read_labels_csv(labels_csv: Path, root: Path) -> Tuple[List[Tuple[str, int]], List[str]]:
    classes: List[str] = []
    samples: List[Tuple[str, int]] = []
    with labels_csv.open('r', encoding='utf8') as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or len(row) < 2:
                continue
            rel_path, label = row[0].strip(), row[1].strip()
            image_path = root / rel_path
            if not image_path.exists():
                continue
            if label not in classes:
                classes.append(label)
            samples.append((str(image_path), classes.index(label)))
    return samples, classes


def make_dataset(root: Path, labels_csv: Optional[Path], transform: transforms.Compose) -> Tuple[Dataset, List[str]]:
    if labels_csv:
        samples, classes = read_labels_csv(labels_csv, root)
        dataset = LabelDataset(samples, transform)
        return dataset, classes

    folder_dataset = ImageFolder(root, transform=transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transform,
    ]))
    return folder_dataset, folder_dataset.classes


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, dim=1)
        correct += (preds == targets).sum().item()
        total += inputs.size(0)

    return running_loss / total, correct / total if total else 0.0


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, dim=1)
            correct += (preds == targets).sum().item()
            total += inputs.size(0)
    return running_loss / total, correct / total if total else 0.0


def save_model(model: nn.Module, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(path))


def load_model(path: Path, num_classes: int, backbone: str, device: torch.device) -> nn.Module:
    model = build_model(num_classes, backbone=backbone)
    model.load_state_dict(torch.load(str(path), map_location=device))
    model.to(device)
    model.eval()
    return model


def build_report(label: str, confidence: float, image_path: str) -> str:
    lines = [
        f'PRIMARY CLASSIFICATION: {label}',
        f'CONFIDENCE SCORE: {int(confidence * 100)}%',
        'IMAGE QUALITY: Not evaluated by model',
        'KEY FINDINGS:',
        f'- Prediction generated by a deep learning model for {image_path}',
        'CLINICAL RECOMMENDATION: Review by radiologist required before clinical use.',
    ]
    return '\n'.join(lines)


def infer_images(
    image_paths: List[Path],
    model: nn.Module,
    class_names: List[str],
    transform: transforms.Compose,
    output_dir: Path,
) -> List[Dict[str, Any]]:
    summary_rows: List[Dict[str, Any]] = []
    output_dir.mkdir(parents=True, exist_ok=True)

    for image_path in image_paths:
        image = Image.open(image_path).convert('L')
        input_tensor = transform(image).unsqueeze(0)
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0].cpu().numpy()
            predicted_idx = int(probabilities.argmax())
            label = class_names[predicted_idx]
            confidence = float(probabilities[predicted_idx])

        report_text = build_report(label, confidence, str(image_path))
        report_filename = image_path.relative_to(image_path.anchor).as_posix().replace('/', '__') + '.txt'
        report_path = output_dir / report_filename
        report_path.write_text(f'Image: {image_path}\n\n{report_text}', encoding='utf8')

        summary_rows.append({
            'image_path': str(image_path),
            'report_path': str(report_path),
            'classification': label,
            'confidence': int(confidence * 100),
            'key_findings': report_text,
            'radiologist_review_required': 'YES',
        })

    return summary_rows


def write_csv_summary(outdir: Path, rows: List[Dict[str, Any]]) -> None:
    csv_path = outdir / 'summary.csv'
    with csv_path.open('w', newline='', encoding='utf8') as csvfile:
        fieldnames = [
            'image_path',
            'report_path',
            'classification',
            'confidence',
            'radiologist_review_required',
            'key_findings',
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Deep learning mammogram analyzer.')
    parser.add_argument('--mode', choices=['train', 'infer'], required=True,
                        help='Train a model or run inference on new images.')
    parser.add_argument('--data-root', type=Path, help='Training root folder or labeled image root.')
    parser.add_argument('--labels-csv', type=Path,
                        help='Optional CSV with image_path,label relative to --data-root for training.')
    parser.add_argument('--infer-root', type=Path,
                        help='Root folder for inference images.')
    parser.add_argument('--model-path', type=Path, help='Model weights path for inference or saving.')
    parser.add_argument('--output-dir', type=Path, default=Path('analysis_reports'),
                        help='Output folder for reports, summaries, and saved weights.')
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs.')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size for training.')
    parser.add_argument('--learning-rate', type=float, default=1e-4, help='Learning rate for training.')
    parser.add_argument('--image-size', type=int, default=224, help='Image size for model input.')
    parser.add_argument('--train-split', type=float, default=0.8,
                        help='Fraction of labeled images used for training.')
    parser.add_argument('--backbone', choices=['resnet18', 'resnet34'], default='resnet18',
                        help='Model backbone architecture.')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if args.mode == 'train':
        if args.data_root is None:
            raise ValueError('--data-root is required for training')
        transform = default_transforms(args.image_size)
        dataset, class_names = make_dataset(args.data_root, args.labels_csv, transform)
        if len(class_names) < 2:
            raise ValueError('Training requires at least two classes.')

        train_size = int(len(dataset) * args.train_split)
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

        model = build_model(len(class_names), backbone=args.backbone).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        model_path = args.model_path or (args.output_dir / 'mammo_model.pth')

        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)
            print(f'Epoch {epoch}/{args.epochs}: train_loss={train_loss:.4f}, train_acc={train_acc:.3f}, '
                  f'val_loss={val_loss:.4f}, val_acc={val_acc:.3f}')

        save_model(model, model_path)
        classes_path = args.output_dir / 'classes.txt'
        classes_path.write_text('\n'.join(class_names), encoding='utf8')
        print(f'Model saved to {model_path} with {len(class_names)} classes.')

    elif args.mode == 'infer':
        if args.infer_root is None or args.model_path is None:
            raise ValueError('--infer-root and --model-path are required for inference')
        classes_path = args.model_path.parent / 'classes.txt'
        if not classes_path.exists():
            raise FileNotFoundError(f'Class names file not found at {classes_path}')
        class_names = classes_path.read_text(encoding='utf8').splitlines()
        model = load_model(args.model_path, len(class_names), args.backbone, device)
        transform = default_transforms(args.image_size)
        image_paths = collect_image_paths(args.infer_root)
        report_dir = args.output_dir
        summary_rows = infer_images(image_paths, model, class_names, transform, report_dir)
        write_csv_summary(report_dir, summary_rows)
        print(f'Inference completed on {len(image_paths)} images. Reports written to {report_dir}.')


if __name__ == '__main__':
    main()
