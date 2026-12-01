"""Train the LRCN behaviour model (paper section 3.3 / 4.2).

Dataset layout (video files, any of mp4/avi/mov/mkv/mpg/mpeg):

    dataset/
      normal/       walking, standing, sitting, ... videos
      suspicious/   fighting, burglary, forced entry, ... videos

Examples
    python train_lrcn.py --data dataset
    python train_lrcn.py --data dataset --clips-per-video 8 --epochs 70   # long videos (UCF-Crime)

Outputs (in models/): lrcn.keras, classes.json, accuracy_loss.png, confusion_matrix.png, report.txt
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import config
from behavior import build_lrcn, preprocess_frame

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".mpg", ".mpeg"}
CLASSES = ["normal", "suspicious"]


def extract_clips(video_path, clips, seq_len):
    """Split a video into `clips` equal parts and take `seq_len` evenly spaced frames from each."""
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < seq_len:
        cap.release()
        return []
    out = []
    seg = total // clips
    for c in range(clips):
        start = c * seg
        idxs = np.linspace(start, start + seg - 1, seq_len).astype(int)
        frames = []
        for i in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(preprocess_frame(frame))
        if len(frames) == seq_len:
            out.append(np.stack(frames))
    cap.release()
    return out


def load_dataset(root, clips, seq_len):
    X, y = [], []
    for label, cls in enumerate(CLASSES):
        files = [p for p in sorted((root / cls).rglob("*")) if p.suffix.lower() in VIDEO_EXT]
        print(f"[data] {cls}: {len(files)} videos")
        for i, f in enumerate(files, 1):
            for clip in extract_clips(f, clips, seq_len):
                X.append(clip)
                y.append(label)
            if i % 25 == 0:
                print(f"       ...{i}/{len(files)}")
    if not X:
        raise SystemExit("No clips extracted - check the dataset folder layout.")
    return np.array(X, dtype=np.float32), np.array(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset", type=Path)
    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--clips-per-video", type=int, default=1)
    ap.add_argument("--no-augment", action="store_true", help="disable horizontal-flip augmentation")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import train_test_split
    from sklearn.utils.class_weight import compute_class_weight
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
    from tensorflow.keras.utils import to_categorical

    out_dir = config.BASE_DIR / "models"
    out_dir.mkdir(exist_ok=True)

    X, y = load_dataset(args.data, args.clips_per_video, config.SEQUENCE_LENGTH)
    print("[data] clips:", X.shape, "class counts:", np.bincount(y))

    # paper: 75% training / 25% testing
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    if not args.no_augment:
        Xtr = np.concatenate([Xtr, Xtr[:, :, :, ::-1, :]])       # mirror every training clip
        ytr = np.concatenate([ytr, ytr])
    weights = compute_class_weight("balanced", classes=np.unique(ytr), y=ytr)
    class_weight = {int(c): float(w) for c, w in zip(np.unique(ytr), weights)}

    model = build_lrcn()
    model.summary()
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True, verbose=1),
        ModelCheckpoint(str(out_dir / "lrcn.keras"), monitor="val_loss", save_best_only=True),
    ]
    hist = model.fit(Xtr, to_categorical(ytr, 2), validation_data=(Xte, to_categorical(yte, 2)),
                     epochs=args.epochs, batch_size=args.batch, shuffle=True,
                     class_weight=class_weight, callbacks=callbacks)

    model.save(out_dir / "lrcn.keras")
    (out_dir / "classes.json").write_text(json.dumps(CLASSES))

    # ---- evaluation ----
    pred = np.argmax(model.predict(Xte, batch_size=args.batch), axis=1)
    report = classification_report(yte, pred, target_names=CLASSES, digits=3)
    cm = confusion_matrix(yte, pred)
    (out_dir / "report.txt").write_text(report + "\nConfusion matrix:\n" + str(cm))
    print(report)
    print(cm)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist.history["accuracy"], label="accuracy")
    ax[0].plot(hist.history["val_accuracy"], label="val_accuracy")
    ax[0].set_title("Total Accuracy vs Total Validation Accuracy"); ax[0].legend()
    ax[1].plot(hist.history["loss"], label="loss")
    ax[1].plot(hist.history["val_loss"], label="val_loss")
    ax[1].set_title("Loss vs Validation Loss"); ax[1].legend()
    fig.tight_layout(); fig.savefig(out_dir / "accuracy_loss.png", dpi=150)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], CLASSES); ax.set_yticks([0, 1], CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
    fig.tight_layout(); fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    print(f"\nSaved model + plots to {out_dir}")


if __name__ == "__main__":
    main()
