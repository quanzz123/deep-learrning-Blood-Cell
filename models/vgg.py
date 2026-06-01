import tensorflow as tf
from tensorflow.keras import layers, models


def build_vgg16_native(input_shape, num_classes):
    """
    Xây dựng mô hình VGG16 theo cách tự định nghĩa.

    Kiến trúc gồm 5 block tích chập:
        - Block 1: 2 lớp Conv
        - Block 2: 2 lớp Conv
        - Block 3: 3 lớp Conv
        - Block 4: 3 lớp Conv
        - Block 5: 3 lớp Conv

    Sau đó là phần phân lớp với các lớp Dense.

    Ghi chú:
    - Đây là VGG16 theo tinh thần kiến trúc gốc.
    - Tuy nhiên số nút Dense có thể giữ nguyên 4096 như bản gốc,
      hoặc giảm xuống để phù hợp với dữ liệu nhỏ hơn.
    - Ở đây tôi giữ bản dễ chạy hơn: Dense 512 -> 256 -> softmax.
    """

    model = models.Sequential([
        layers.Input(shape=input_shape),

        # =====================================
        # Block 1
        # =====================================
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2), strides=2),

        # =====================================
        # Block 2
        # =====================================
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2), strides=2),

        # =====================================
        # Block 3
        # =====================================
        layers.Conv2D(256, (3, 3), padding="same", activation="relu"),
        layers.Conv2D(256, (3, 3), padding="same", activation="relu"),
        layers.Conv2D(256, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2), strides=2),

        # =====================================
        # Block 4
        # =====================================
        layers.Conv2D(512, (3, 3), padding="same", activation="relu"),
        layers.Conv2D(512, (3, 3), padding="same", activation="relu"),
        layers.Conv2D(512, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2), strides=2),

        # =====================================
        # Block 5
        # =====================================
        layers.Conv2D(512, (3, 3), padding="same", activation="relu"),
        layers.Conv2D(512, (3, 3), padding="same", activation="relu"),
        layers.Conv2D(512, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2), strides=2),

        # =====================================
        # Phần phân lớp
        # =====================================
        layers.Flatten(),
        layers.Dense(512, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax")
    ])

    return model

def build_vgg16_app(input_shape, num_classes, pretrained=False, trainable_base=False):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    weights = "imagenet" if pretrained else None

    base_model = tf.keras.applications.VGG16(
        include_top=False,
        weights=weights,
        input_shape=input_shape
    )

    base_model.trainable = trainable_base

    inputs = layers.Input(shape=input_shape)
    x = tf.keras.applications.vgg16.preprocess_input(inputs)

    if pretrained:
        x = base_model(x, training=False)
    else:
        x = base_model(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs)
    return model
