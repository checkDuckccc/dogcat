import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_artifacts(
    weights_path: str = "outputs/best_model.keras",
    labels_path: str = "outputs/labels.json",
) -> Tuple[tf.keras.Model, List[str], int]:
    model = tf.keras.models.load_model(weights_path)
    meta_file = Path(labels_path)
    if meta_file.is_file():
        with meta_file.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        classes = meta.get("classes", ["cat", "dog"])
        img_size = int(meta.get("img_size", 224))
    else:
        classes = ["cat", "dog"]
        img_size = 224
    return model, classes, img_size


def predict_image(
    image: Image.Image,
    model: tf.keras.Model,
    classes: List[str],
    img_size: int,
) -> Dict[str, float]:
    resized = image.convert("RGB").resize((img_size, img_size))
    arr = np.asarray(resized, dtype=np.float32)
    batch = np.expand_dims(arr, axis=0)
    probs = model.predict(batch, verbose=0)[0].tolist()
    return {label: float(prob) for label, prob in zip(classes, probs)}


def collect_images(target: str) -> List[Path]:
    path = Path(target)
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    raise FileNotFoundError(f"未找到图片或目录: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="使用 TensorFlow/Keras 模型预测猫狗图片")
    parser.add_argument("--image", type=str, required=True, help="图片路径或文件夹路径")
    parser.add_argument("--weights", type=str, default="outputs/best_model.keras", help="模型路径")
    parser.add_argument("--labels", type=str, default="outputs/labels.json", help="标签配置路径")
    args = parser.parse_args()

    model, classes, img_size = load_artifacts(args.weights, args.labels)
    images = collect_images(args.image)

    if not images:
        print("目录中没有找到支持的图片文件。")
        return

    for img_path in images:
        with Image.open(img_path) as img:
            scores = predict_image(img, model, classes, img_size)
        best_label, best_score = max(scores.items(), key=lambda x: x[1])
        detail = ", ".join(f"{k}: {v:.2%}" for k, v in scores.items())
        print(f"{img_path.name} -> {best_label} ({best_score:.2%}) | {detail}")


if __name__ == "__main__":
    main()
