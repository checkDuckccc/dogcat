"""Export outputs/best_model.keras to a clean TensorFlow.js GraphModel in dist/model/.

Usage:
    pip install tensorflowjs
    python scripts/export_tfjs.py
    python scripts/export_tfjs.py --quantize float16
    python scripts/export_tfjs.py --quantize uint8
"""

import argparse
import json
import shutil
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = ROOT / "outputs" / "best_model.keras"
DEFAULT_LABELS = ROOT / "outputs" / "labels.json"
DEFAULT_OUT_DIR = ROOT / "edgeone-web" / "model"


def _load_meta(labels_path: Path) -> dict:
    if labels_path.is_file():
        with labels_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {"classes": ["cats", "dogs"], "img_size": 224, "arch": "mobilenet_v2"}


def _preprocess_numpy(arr: np.ndarray, arch: str) -> np.ndarray:
    x = arr.astype(np.float32)
    if arch == "mobilenet_v2":
        return (x / 127.5) - 1.0
    if arch == "resnet50":
        # RGB -> BGR then subtract ImageNet mean
        x = x[..., ::-1].copy()
        x[..., 0] -= 103.939
        x[..., 1] -= 116.779
        x[..., 2] -= 123.68
        return x
    return x / 255.0


def _build_inference_model(full_model: tf.keras.Model, img_size: int) -> tf.keras.Model:
    """Rebuild inference graph without data_augmentation or preprocess_input ops.

    Matches src/model.py:
        Input -> data_augmentation -> preprocess_input -> backbone -> GAP -> Dropout -> Dense(softmax)
    """
    backbone = None
    gap = None
    dense = None

    for layer in full_model.layers:
        name = layer.name.lower()
        if isinstance(layer, tf.keras.Model) and name != "data_augmentation":
            backbone = layer
        elif isinstance(layer, tf.keras.layers.GlobalAveragePooling2D):
            gap = layer
        elif isinstance(layer, tf.keras.layers.Dense):
            dense = layer

    if backbone is None or dense is None:
        raise RuntimeError(
            "未能自动识别 backbone 或 Dense 分类层，请检查模型结构是否与 src/model.py 一致。"
        )

    inputs = tf.keras.Input(shape=(img_size, img_size, 3), name="image")
    x = backbone(inputs, training=False)
    if gap is not None:
        x = gap(x)
    else:
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
    outputs = dense(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="cat_dog_inference")


def _verify_parity(full_model: tf.keras.Model, infer_model: tf.keras.Model, img_size: int, arch: str):
    rng = np.random.default_rng(42)
    sample = rng.uniform(0, 255, size=(1, img_size, img_size, 3)).astype(np.float32)

    orig_probs = full_model(sample, training=False).numpy()
    pre = _preprocess_numpy(sample, arch)
    new_probs = infer_model(pre, training=False).numpy()

    max_diff = float(np.max(np.abs(orig_probs - new_probs)))
    print(f"[校验] 原模型输出: {orig_probs[0].round(5).tolist()}")
    print(f"[校验] 导出模型输出: {new_probs[0].round(5).tolist()} (max_diff={max_diff:.6f})")
    if max_diff > 1e-3:
        print(
            "[警告] 输出差异大于 1e-3，请检查 src/model.py 的预处理方式是否与当前模型一致。",
            file=sys.stderr,
        )


def _export_saved_model(model: tf.keras.Model, export_dir: Path) -> None:
    if hasattr(model, "export"):
        # Keras 3 / TF 2.16+
        model.export(str(export_dir))
    else:
        tf.saved_model.save(model, str(export_dir))


def _patch_tfjs_compat() -> None:
    """Work around old tensorflowjs incompatibilities with NumPy 2.x and TF 2.16+."""
    aliases = {
        "object": object,
        "bool": bool,
        "int": int,
        "float": float,
        "complex": complex,
        "str": str,
    }
    for name, target in aliases.items():
        if not hasattr(np, name):
            setattr(np, name, target)

    # TF 2.16+ removed tf.compat.v1.estimator, which breaks old tensorflow_hub on import.
    # Local SavedModel conversion does not use tensorflow_hub, so stub it safely.
    if "tensorflow_hub" not in sys.modules:
        stub = types.ModuleType("tensorflow_hub")
        stub.__getattr__ = lambda _name: None  # type: ignore[attr-defined]
        sys.modules["tensorflow_hub"] = stub


def _convert_to_tfjs(saved_model_dir: Path, out_dir: Path, quantize: str) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _patch_tfjs_compat()
    try:
        from tensorflowjs.converters.converter import convert
    except ImportError as exc:
        raise RuntimeError(
            "未安装 tensorflowjs，请先运行: pip install tensorflowjs"
        ) from exc

    argv = [
        "--input_format=tf_saved_model",
        "--output_format=tfjs_graph_model",
        "--signature_name=serving_default",
        "--saved_model_tags=serve",
    ]
    if quantize == "float16":
        argv.append("--quantize_float16=*")
    elif quantize == "uint8":
        argv.append("--quantize_uint8=*")

    argv.append(str(saved_model_dir))
    argv.append(str(out_dir))
    print(f"[转换] 执行: tensorflowjs_converter {' '.join(argv)}")
    convert(argv)


def main() -> None:
    parser = argparse.ArgumentParser(description="导出猫狗识别模型为 TensorFlow.js 格式")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--quantize",
        choices=("float16", "uint8", "none"),
        default="float16",
        help="量化方式：float16（推荐，体积减半精度几乎无损）/ uint8（更小）/ none",
    )
    args = parser.parse_args()

    if not args.weights.is_file():
        print(f"未找到模型文件: {args.weights}", file=sys.stderr)
        sys.exit(1)

    meta = _load_meta(args.labels)
    img_size = int(meta.get("img_size", 224))
    arch = meta.get("arch", "mobilenet_v2")
    classes = meta.get("classes", ["cats", "dogs"])

    print(f"[加载] {args.weights} (arch={arch}, img_size={img_size}, classes={classes})")
    full_model = tf.keras.models.load_model(str(args.weights), compile=False)

    infer_model = _build_inference_model(full_model, img_size)
    _verify_parity(full_model, infer_model, img_size, arch)

    with tempfile.TemporaryDirectory(prefix="dogcat_savedmodel_") as tmp:
        saved_dir = Path(tmp) / "saved_model"
        print(f"[导出] 保存临时 SavedModel 到 {saved_dir}")
        _export_saved_model(infer_model, saved_dir)
        _convert_to_tfjs(saved_dir, args.out_dir, args.quantize)

    out_meta = {
        "classes": classes,
        "img_size": img_size,
        "arch": arch,
        "preprocess": arch,
        "quantize": args.quantize,
        "model_url": "./model/model.json",
    }
    meta_path = args.out_dir / "meta.json"
    meta_path.write_text(json.dumps(out_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    total_bytes = sum(p.stat().st_size for p in args.out_dir.rglob("*") if p.is_file())
    print(f"[完成] 已输出到 {args.out_dir}（总大小 {total_bytes / (1024 * 1024):.2f} MB）")
    print("[下一步] 将 dist/ 目录部署到 EdgeOne Pages 即可。")


if __name__ == "__main__":
    main()
