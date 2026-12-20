import argparse
import json
import sys
from pathlib import Path

import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import create_datasets
from src.model import SUPPORTED_ARCHS, build_model


def train(args: argparse.Namespace) -> None:
    gpus = tf.config.list_physical_devices("GPU")
    print(f"检测到 GPU 数量: {len(gpus)}")

    train_ds, val_ds, class_names = create_datasets(
        data_dir=args.data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
    )
    print(f"检测到类别: {class_names}")

    model = build_model(
        arch=args.arch,
        num_classes=len(class_names),
        img_size=args.img_size,
        pretrained=not args.no_pretrained,
        freeze_backbone=not args.unfreeze_backbone,
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = output_dir / "best_model.keras"
    labels_path = output_dir / "labels.json"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        )
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    with labels_path.open("w", encoding="utf-8") as f:
        json.dump(
            {"classes": class_names, "img_size": args.img_size, "arch": args.arch},
            f,
            ensure_ascii=False,
            indent=2,
        )

    best_val_acc = max(history.history.get("val_accuracy", [0.0]))
    print(f"训练完成，最佳验证准确率: {best_val_acc:.4f}")
    print(f"模型已保存至: {best_model_path}")
    print(f"标签配置已保存至: {labels_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用 TensorFlow/Keras 训练猫狗分类模型")
    parser.add_argument("--data-dir", type=str, default="data", help="数据集根目录")
    parser.add_argument("--output-dir", type=str, default="outputs", help="模型输出目录")
    parser.add_argument("--arch", type=str, default="mobilenet_v2", choices=SUPPORTED_ARCHS)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--unfreeze-backbone", action="store_true", help="解冻主干网络进行全量微调")
    parser.add_argument("--no-pretrained", action="store_true", help="不使用 ImageNet 预训练权重")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
