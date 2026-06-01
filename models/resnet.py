import tensorflow as tf
from tensorflow.keras import layers, models


# ==========================================
# 1. BLOCK CƠ BẢN: BOTTLENECK BLOCK
# ==========================================
def bottleneck_block(x, filters, stride=1):
    """
    Bottleneck block của ResNet50:
        1x1 -> 3x3 -> 1x1 + shortcut

    filters: số filter của lớp Conv giữa (3x3)
    stride: dùng để giảm kích thước feature map
    """

    shortcut = x

    # -------- Conv 1x1 --------
    x = layers.Conv2D(filters, (1, 1), strides=stride, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # -------- Conv 3x3 --------
    x = layers.Conv2D(filters, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # -------- Conv 1x1 --------
    x = layers.Conv2D(filters * 4, (1, 1), padding="same")(x)
    x = layers.BatchNormalization()(x)

    # -------- Shortcut --------
    # Nếu kích thước không khớp thì cần Conv để đồng bộ
    if shortcut.shape[-1] != filters * 4 or stride != 1:
        shortcut = layers.Conv2D(filters * 4, (1, 1), strides=stride, padding="same")(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)

    # -------- Add --------
    x = layers.Add()([x, shortcut])
    x = layers.ReLU()(x)

    return x


# ==========================================
# 2. RESNET50 TỰ XÂY
# ==========================================
def build_resnet50_native(input_shape, num_classes):
    """
    Xây dựng ResNet50 từ đầu (theo kiến trúc chuẩn).

    Cấu trúc:
    - Conv7x7
    - MaxPool
    - 4 stage:
        [3, 4, 6, 3] bottleneck blocks
    """

    inputs = layers.Input(shape=input_shape)

    # -------- Stem --------
    x = layers.Conv2D(64, (7, 7), strides=2, padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((3, 3), strides=2, padding="same")(x)

    # =====================================
    # Stage 1: 3 blocks
    # =====================================
    x = bottleneck_block(x, 64, stride=1)
    x = bottleneck_block(x, 64)
    x = bottleneck_block(x, 64)

    # =====================================
    # Stage 2: 4 blocks
    # =====================================
    x = bottleneck_block(x, 128, stride=2)
    x = bottleneck_block(x, 128)
    x = bottleneck_block(x, 128)
    x = bottleneck_block(x, 128)

    # =====================================
    # Stage 3: 6 blocks
    # =====================================
    x = bottleneck_block(x, 256, stride=2)
    for _ in range(5):
        x = bottleneck_block(x, 256)

    # =====================================
    # Stage 4: 3 blocks
    # =====================================
    x = bottleneck_block(x, 512, stride=2)
    x = bottleneck_block(x, 512)
    x = bottleneck_block(x, 512)

    # -------- Classifier --------
    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)

    return model


# ==========================================
# 3. RESNET50 KERAS API
# ==========================================
def build_resnet50_app(input_shape, num_classes, pretrained=False, trainable_base=False):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    # Sử dụng ResNet50 từ keras.applications
    weights = "imagenet" if pretrained else None

    base_model = tf.keras.applications.ResNet50(
        include_top=False,
        weights=weights,
        input_shape=input_shape
    )

    base_model.trainable = trainable_base

    inputs = layers.Input(shape=input_shape)
    x = tf.keras.applications.resnet.preprocess_input(inputs)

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
