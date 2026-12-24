import glob
import json
import os

import numpy as np
import tensorflow as tf

MODEL_DIR = "ml/saved_models"
IMG_SIZE = 224
_cache = {}


def _model(name):
    if name not in _cache:
        _cache[name] = tf.keras.models.load_model(f"{MODEL_DIR}/{name}_final.keras")
    return _cache[name]


def _load(path):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    return tf.expand_dims(img, 0)


def predict_chest(path):
    meta = json.load(open(f"{MODEL_DIR}/model_meta.json"))["chest"]
    p = float(_model("chest").predict(_load(path), verbose=0)[0][0])
    found = p >= meta["threshold"]
    return {
        "scan": "chest_xray",
        "finding": "Pneumonia signs" if found else "No pneumonia signs",
        "score_percent": int(round(p * 100)),
        "threshold_percent": int(round(meta["threshold"] * 100)),
    }


def predict_brain(path):
    meta = json.load(open(f"{MODEL_DIR}/model_meta.json"))["brain"]
    probs = _model("brain").predict(_load(path), verbose=0)[0]
    k = int(np.argmax(probs))
    return {
        "scan": "brain_mri",
        "finding": meta["classes"][k],
        "confidence_percent": int(round(float(probs[k]) * 100)),
        "all_scores": {c: int(round(float(s) * 100)) for c, s in zip(meta["classes"], probs)},
    }


def first_file(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.*")))
    return files[0]


if __name__ == "__main__":
    chest = "ml/data/raw/chest_xray/chest_xray/test"
    brain = "ml/data/raw/brain_mri/Testing"

    for cls in ["NORMAL", "PNEUMONIA"]:
        f = first_file(os.path.join(chest, cls))
        print("Real:", cls, "->", predict_chest(f))
    print()
    for cls in ["glioma", "meningioma", "notumor", "pituitary"]:
        f = first_file(os.path.join(brain, cls))
        print("Real:", cls, "->", predict_brain(f))