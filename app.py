from pathlib import Path

import gradio as gr
from PIL import Image

from src.predict import load_artifacts, predict_image

WEIGHTS_PATH = Path("outputs/best_model.keras")
LABELS_PATH = Path("outputs/labels.json")

_CACHE = {"model": None, "classes": None, "img_size": 224}


def _get_model():
    if _CACHE["model"] is None:
        if not WEIGHTS_PATH.is_file():
            raise FileNotFoundError(
                f"未找到模型文件 {WEIGHTS_PATH}，请先运行: python src/train.py"
            )
        model, classes, img_size = load_artifacts(str(WEIGHTS_PATH), str(LABELS_PATH))
        _CACHE["model"] = model
        _CACHE["classes"] = classes
        _CACHE["img_size"] = img_size
    return _CACHE["model"], _CACHE["classes"], _CACHE["img_size"]


def classify(image: Image.Image):
    if image is None:
        return {}
    model, classes, img_size = _get_model()
    return predict_image(image, model, classes, img_size)


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", label="上传猫或狗的图片"),
    outputs=gr.Label(num_top_classes=2, label="识别结果"),
    title="猫狗识别演示 (TensorFlow)",
    description="上传一张图片，模型将输出属于 cat / dog 的置信度。",
)


if __name__ == "__main__":
    demo.launch()
