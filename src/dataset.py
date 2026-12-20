from pathlib import Path
from typing import List, Tuple

import tensorflow as tf


def create_datasets(
    data_dir: str,
    img_size: int = 224,
    batch_size: int = 16,
    seed: int = 42,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, List[str]]:
    root = Path(data_dir)
    train_dir = root / "train"
    val_dir = root / "val"

    if not train_dir.is_dir():
        raise FileNotFoundError(f"未找到训练目录: {train_dir}")
    if not val_dir.is_dir():
        raise FileNotFoundError(f"未找到验证目录: {val_dir}")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        str(train_dir),
        image_size=(img_size, img_size),
        batch_size=batch_size,
        label_mode="int",
        shuffle=True,
        seed=seed,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        str(val_dir),
        image_size=(img_size, img_size),
        batch_size=batch_size,
        label_mode="int",
        shuffle=False,
    )

    class_names = list(train_ds.class_names)
    if len(class_names) < 2:
        raise ValueError(f"训练目录至少需要 2 个类别文件夹，当前发现: {class_names}")

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=autotune)
    val_ds = val_ds.prefetch(buffer_size=autotune)
    return train_ds, val_ds, class_names
