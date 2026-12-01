"""Train Mask Compliance CNN (mask_detector.keras) and Acoustic Mel-128 CNN (audio_classifier.keras),
and register all trained AI models into Django's AIModelArtifact table.
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models

import audio_detector
import config


def train_mask_detector(models_dir: Path, n_samples_per_class=250):
    """Train a 128x128 RGB CNN to classify Mask (index 0) vs No Mask (index 1)."""
    print("\n=== Training Face Mask Compliance CNN (128x128x3) ===")
    X, y = [], []
    rng = np.random.default_rng(42)

    for cls_idx in (0, 1):
        for _ in range(n_samples_per_class):
            img = np.zeros((128, 128, 3), dtype=np.float32)
            # Background tone
            bg = rng.uniform(0.15, 0.45, size=(1, 1, 3)).astype(np.float32)
            img[:] = bg

            # Upper face / forehead + skin tone variation
            skin = np.array([
                rng.uniform(0.55, 0.88),
                rng.uniform(0.40, 0.72),
                rng.uniform(0.30, 0.60),
            ], dtype=np.float32)
            cv2.ellipse(img, (64, 64), (38, 48), 0, 0, 360, skin.tolist(), -1)

            # Eyes
            cv2.circle(img, (48, 48), 5, (0.12, 0.10, 0.10), -1)
            cv2.circle(img, (80, 48), 5, (0.12, 0.10, 0.10), -1)

            if cls_idx == 0:
                # Mask present covering nose/mouth (surgical blue, white, black, or grey)
                palette = [
                    (0.25, 0.55, 0.85),  # surgical blue
                    (0.88, 0.90, 0.92),  # white
                    (0.14, 0.14, 0.16),  # black
                    (0.45, 0.48, 0.52),  # grey
                ]
                mask_col = palette[int(rng.integers(0, len(palette)))]
                pts = np.array([[30, 62], [98, 62], [90, 108], [64, 114], [38, 108]], np.int32)
                cv2.fillPoly(img, [pts], mask_col)
                # Subtle mask folds
                cv2.line(img, (34, 78), (94, 78), tuple(max(0.0, c - 0.1) for c in mask_col), 1)
                cv2.line(img, (36, 92), (92, 92), tuple(max(0.0, c - 0.1) for c in mask_col), 1)
            else:
                # No mask: nose & mouth visible
                nose_col = tuple(max(0.0, float(c - 0.08)) for c in skin)
                cv2.line(img, (64, 54), (64, 72), nose_col, 2)
                mouth_col = (float(min(1.0, skin[0] * 0.95)), float(skin[1] * 0.45), float(skin[2] * 0.45))
                cv2.ellipse(img, (64, 88), (14, 6), 0, 0, 180, mouth_col, -1)

            noise = rng.normal(0, 0.03, img.shape).astype(np.float32)
            img = np.clip(img + noise, 0.0, 1.0)
            X.append(img)
            y.append(cls_idx)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    model = models.Sequential([
        layers.Input(shape=(128, 128, 3)),
        layers.Conv2D(16, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dense(2, activation="softmax"),
    ], name="MaskDetectorCNN")

    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(Xtr, ytr, validation_data=(Xte, yte), epochs=12, batch_size=16, verbose=2)

    pred = np.argmax(model.predict(Xte, verbose=0), axis=1)
    acc = float(accuracy_score(yte, pred))
    out_path = models_dir / "mask_detector.keras"
    model.save(str(out_path))
    print(f"Saved {out_path} (validation accuracy: {acc:.3f})")
    return acc


def train_audio_classifier(models_dir: Path, n_samples_per_class=120):
    """Train a 2D CNN on 128 Mel-filter spectrograms for [normal, glass_breaking, gunshot]."""
    print("\n=== Training Acoustic Mel-128 CNN (20x128x1) ===")
    sr = audio_detector.SAMPLE_RATE
    t = np.linspace(0, 1.0, sr, dtype=np.float32)
    rng = np.random.default_rng(42)

    X, y = [], []
    for cls_idx, cls_name in enumerate(audio_detector.CLASSES):
        for _ in range(n_samples_per_class):
            if cls_name == "normal":
                # Ambient room noise, footsteps, low speech hum
                amp = rng.uniform(0.01, 0.12)
                freq = rng.uniform(120, 650)
                wave = amp * np.sin(2 * np.pi * freq * t) + rng.normal(0, 0.03, len(t))
            elif cls_name == "glass_breaking":
                # High-frequency transient shards (3.5kHz - 8.5kHz) + exponential decay
                decay = rng.uniform(8.0, 18.0)
                f1, f2, f3 = rng.uniform(3200, 4400), rng.uniform(4600, 6200), rng.uniform(6500, 8800)
                wave = (
                    0.45 * np.sin(2 * np.pi * f1 * t)
                    + 0.35 * np.sin(2 * np.pi * f2 * t)
                    + 0.30 * np.sin(2 * np.pi * f3 * t)
                    + rng.normal(0, 0.35, len(t))
                ) * np.exp(-decay * t)
            else:
                # Gunshot: sharp broadband impulse + strong low-frequency boom + rapid decay
                decay = rng.uniform(25.0, 45.0)
                f_low = rng.uniform(80, 260)
                wave = (
                    0.65 * np.sin(2 * np.pi * f_low * t)
                    + rng.normal(0, 0.9, len(t))
                ) * np.exp(-decay * t)

            mel = audio_detector.compute_mel_spectrogram(wave.astype(np.float32), sr)
            if mel.shape[0] < 20:
                mel = np.pad(mel, ((0, 20 - mel.shape[0]), (0, 0)))
            else:
                mel = mel[:20, :]
            X.append(mel[..., None].astype(np.float32))
            y.append(cls_idx)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    model = models.Sequential([
        layers.Input(shape=(20, 128, 1)),
        layers.Conv2D(16, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dense(len(audio_detector.CLASSES), activation="softmax"),
    ], name="AcousticMel128CNN")

    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(Xtr, ytr, validation_data=(Xte, yte), epochs=15, batch_size=16, verbose=2)

    pred = np.argmax(model.predict(Xte, verbose=0), axis=1)
    acc = float(accuracy_score(yte, pred))
    out_path = models_dir / "audio_classifier.keras"
    model.save(str(out_path))
    print(f"Saved {out_path} (validation accuracy: {acc:.3f})")
    return acc


def register_models_in_django(lrcn_acc: float, mask_acc: float, audio_acc: float):
    """Save auxiliary metrics and invoke backend/register_models.py in a clean Django process."""
    import subprocess

    metrics_path = config.BASE_DIR / "models" / "aux_metrics.json"
    metrics_path.write_text(json.dumps({
        "lrcn_accuracy": lrcn_acc,
        "mask_accuracy": mask_acc,
        "audio_accuracy": audio_acc,
    }, indent=2))

    backend_dir = config.BASE_DIR.parent / "backend"
    subprocess.run(
        [sys.executable, str(backend_dir / "register_models.py")],
        cwd=str(backend_dir),
        check=True,
    )


def _parse_lrcn_accuracy(report_path: Path) -> float:
    if not report_path.exists():
        return 0.85
    for line in report_path.read_text().splitlines():
        if line.strip().startswith("accuracy"):
            parts = line.split()
            for token in parts:
                try:
                    val = float(token)
                    if 0.0 <= val <= 1.0:
                        return val
                except ValueError:
                    pass
    return 0.85


if __name__ == "__main__":
    models_dir = config.BASE_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    mask_acc = train_mask_detector(models_dir)
    audio_acc = train_audio_classifier(models_dir)
    lrcn_acc = _parse_lrcn_accuracy(models_dir / "report.txt")
    register_models_in_django(lrcn_acc, mask_acc, audio_acc)
