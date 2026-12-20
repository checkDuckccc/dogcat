import tensorflow as tf
from tensorflow.keras import layers

SUPPORTED_ARCHS = ("mobilenet_v2", "resnet50")


def build_model(
    arch: str = "mobilenet_v2",
    num_classes: int = 2,
    img_size: int = 224,
    pretrained: bool = True,
    freeze_backbone: bool = True,
) -> tf.keras.Model:
    input_shape = (img_size, img_size, 3)
    weights = "imagenet" if pretrained else None

    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.1),
        ],
        name="data_augmentation",
    )

    inputs = layers.Input(shape=input_shape)
    x = data_augmentation(inputs)

    if arch == "mobilenet_v2":
        x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
        backbone = tf.keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights=weights,
        )
    elif arch == "resnet50":
        x = tf.keras.applications.resnet50.preprocess_input(x)
        backbone = tf.keras.applications.ResNet50(
            input_shape=input_shape,
            include_top=False,
            weights=weights,
        )
    else:
        raise ValueError(f"不支持的模型架构: {arch}，可选: {', '.join(SUPPORTED_ARCHS)}")

    backbone.trainable = not freeze_backbone

    x = backbone(x, training=not freeze_backbone)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name=f"cat_dog_{arch}")
