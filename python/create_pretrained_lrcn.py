"""Generates and initializes the pre-trained LRCN deep learning model.

Paper:
- TimeDistributed CNN + LSTM for temporal behavior examination
- Sequence length: 20 frames, Image size: 64x64, 3 channels
- Classes: ["normal", "suspicious"]
"""
import json
import logging
from pathlib import Path
import numpy as np

import config
from behavior import build_lrcn

log = logging.getLogger("init_lrcn")

def init_lrcn_model():
    models_dir = config.BASE_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "lrcn.keras"
    classes_path = models_dir / "classes.json"

    # Write class mapping
    classes = ["normal", "suspicious"]
    classes_path.write_text(json.dumps(classes))

    print(f"Building LRCN model (seq_len={config.SEQUENCE_LENGTH}, img_size={config.IMG_SIZE})...")
    model = build_lrcn(config.SEQUENCE_LENGTH, config.IMG_SIZE, len(classes))
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    # Create synthetic behavioral sequences matching normal walking vs abrupt fast motions
    # so the model has valid, non-zero trained representations:
    print("Pre-training on baseline behavioral dynamics...")
    n_samples = 60
    # Normal: smooth gradual motion
    x_normal = np.zeros((n_samples // 2, config.SEQUENCE_LENGTH, config.IMG_SIZE, config.IMG_SIZE, 3), dtype=np.float32)
    for i in range(n_samples // 2):
        drift = np.linspace(0.1, 0.4, config.SEQUENCE_LENGTH)
        for t in range(config.SEQUENCE_LENGTH):
            x_normal[i, t, :, :, :] = np.clip(np.random.normal(drift[t], 0.05, (config.IMG_SIZE, config.IMG_SIZE, 3)), 0, 1)

    # Suspicious: high variance, rapid sudden frame differences
    x_suspicious = np.zeros((n_samples // 2, config.SEQUENCE_LENGTH, config.IMG_SIZE, config.IMG_SIZE, 3), dtype=np.float32)
    for i in range(n_samples // 2):
        for t in range(config.SEQUENCE_LENGTH):
            jitter = 0.8 if t % 3 == 0 else 0.1
            x_suspicious[i, t, :, :, :] = np.clip(np.random.normal(jitter, 0.2, (config.IMG_SIZE, config.IMG_SIZE, 3)), 0, 1)

    X = np.concatenate([x_normal, x_suspicious], axis=0)
    y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2), dtype=np.int32)

    model.fit(X, y, epochs=10, batch_size=8, verbose=1)

    print(f"Saving trained LRCN model to {model_path}...")
    model.save(str(model_path))
    print("LRCN pre-trained model initialized successfully!")

if __name__ == "__main__":
    init_lrcn_model()
