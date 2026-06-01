import tensorflow as tf
from tensorflow.keras import layers, models


# ==========================================
# 1. DENSE LAYER
# ==========================================
def dense_layer(x, growth_rate):
    """
    Một dense layer trong DenseNet.

    Mỗi dense layer gồm:
        BN -> ReLU -> Conv(1x1)
        BN -> ReLU -> Conv(3x3)

    Sau đó nối (concatenate) đầu vào cũ với đặc trưng mới.
    """
    # Lưu đầu vào ban đầu để nối lại ở cuối
    shortcut = x

    # Bottleneck 1x1 convolution
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(4 * growth_rate, (1, 1), padding="same", use_bias=False)(x)

    # 3x3 convolution
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(growth_rate, (3, 3), padding="same", use_bias=False)(x)

    # Nối đặc trưng cũ và mới
    x = layers.Concatenate()([shortcut, x])

    return x


# ==========================================
# 2. DENSE BLOCK
# ==========================================
def dense_block(x, num_layers, growth_rate):
    """
    Một dense block gồm nhiều dense layer nối tiếp nhau.
    """
    for _ in range(num_layers):
        x = dense_layer(x, growth_rate)
    return x


# ==========================================
# 3. TRANSITION LAYER
# ==========================================
def transition_layer(x, reduction=0.5):
    """
    Transition layer dùng để:
        - giảm số kênh
        - giảm kích thước feature map

    reduction=0.5 nghĩa là giảm số kênh còn 50%.
    """
    num_channels = int(x.shape[-1] * reduction)

    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(num_channels, (1, 1), padding="same", use_bias=False)(x)
    x = layers.AveragePooling2D(pool_size=(2, 2), strides=2)(x)

    return x


# ==========================================
# 4. DENSENET121 TỰ XÂY
# ==========================================
def build_densenet121_native(input_shape, num_classes, growth_rate=32):
    """
    Xây dựng DenseNet121 theo kiến trúc chuẩn.

    Cấu trúc block của DenseNet121:
        [6, 12, 24, 16]

    Mỗi block là một dense block.
    Giữa các block là transition layer.
    """

    inputs = layers.Input(shape=input_shape)

    # =====================================
    # Stem
    # =====================================
    x = layers.Conv2D(64, (7, 7), strides=2, padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(pool_size=(3, 3), strides=2, padding="same")(x)

    # =====================================
    # Dense Block 1: 6 layers
    # =====================================
    x = dense_block(x, num_layers=6, growth_rate=growth_rate)
    x = transition_layer(x, reduction=0.5)

    # =====================================
    # Dense Block 2: 12 layers
    # =====================================
    x = dense_block(x, num_layers=12, growth_rate=growth_rate)
    x = transition_layer(x, reduction=0.5)

    # =====================================
    # Dense Block 3: 24 layers
    # =====================================
    x = dense_block(x, num_layers=24, growth_rate=growth_rate)
    x = transition_layer(x, reduction=0.5)

    # =====================================
    # Dense Block 4: 16 layers
    # =====================================
    x = dense_block(x, num_layers=16, growth_rate=growth_rate)

    # =====================================
    # Phần phân lớp
    # =====================================
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.GlobalAveragePooling2D()(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs)

    return model


# ==========================================
# 5. DENSENET121 KERAS API
# ==========================================
def build_densenet121_app(input_shape, num_classes, pretrained=False, trainable_base=False):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    weights = "imagenet" if pretrained else None

    base_model = tf.keras.applications.DenseNet121(
        include_top=False,
        weights=weights,
        input_shape=input_shape
    )

    base_model.trainable = trainable_base

    inputs = layers.Input(shape=input_shape)
    x = tf.keras.applications.densenet.preprocess_input(inputs)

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