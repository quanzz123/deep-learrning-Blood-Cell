import os
import time
from collections import defaultdict
from types import SimpleNamespace

# Tắt bớt cảnh báo từ TensorFlow
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
import matplotlib.pyplot as plt

from config import CONFIG
from builder import (
    build_model,
    get_current_model_config,
    get_input_shape,
    get_image_size,
    get_batch_size
)
from utils import (
    create_result_dir,
    compute_metrics,
    save_full_report,
    plot_confusion_matrix,
    plot_training_history,
    save_plots,
    predict_on_dataset
)


# =========================================================
# 1. PATHS
# =========================================================
# =========================================================
# 1. PATHS
# =========================================================
def get_paths(base_dir):
    """
    Tạo đường dẫn tới thư mục train, validate và test.
    """
    dataset_root = os.path.join(base_dir, CONFIG["dataset"]["root_dir"])
    train_dir = os.path.join(dataset_root, CONFIG["dataset"].get("train_dir", "Train"))
    val_dir = os.path.join(dataset_root, CONFIG["dataset"].get("val_dir", "Validate"))
    test_dir = os.path.join(dataset_root, CONFIG["dataset"].get("test_dir", "Test"))
    return train_dir, val_dir, test_dir


def check_data_directories(train_dir, val_dir, test_dir):
    """
    Kiểm tra sự tồn tại của thư mục dữ liệu.
    """
    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"Không tìm thấy thư mục train: {train_dir}")

    # val_dir là tùy chọn, không bắt buộc báo lỗi vì có cơ chế Fallback chia tách động
    if not os.path.exists(test_dir):
        raise FileNotFoundError(f"Không tìm thấy thư mục test: {test_dir}")


# =========================================================
# 2. LOAD DATASETS
# =========================================================
def load_datasets(train_dir, val_dir, test_dir):
    """
    Đọc tập train / validation / test.
    Tự động sử dụng thư mục validation chuyên biệt nếu tồn tại,
    ngược lại thực hiện chia tách động từ thư mục train.
    """
    img_height, img_width = get_image_size()
    batch_size = get_batch_size()

    val_split = CONFIG["dataset"]["val_split"]
    seed = CONFIG["dataset"]["seed"]

    # Kiểm tra xem thư mục val_dir có tồn tại thực tế và chứa các lớp con không
    has_dedicated_val = False
    if val_dir and os.path.exists(val_dir):
        # Kiểm tra xem có thư mục con nào bên trong không
        subdirs = [d for d in os.listdir(val_dir) if os.path.isdir(os.path.join(val_dir, d))]
        if len(subdirs) > 0:
            has_dedicated_val = True

    if has_dedicated_val:
        print("\n[INFO] Phát hiện và sử dụng thư mục Validate chuyên biệt!")
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            labels="inferred",
            label_mode="int",
            batch_size=batch_size,
            image_size=(img_height, img_width),
            shuffle=True,
            seed=seed
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            val_dir,
            labels="inferred",
            label_mode="int",
            batch_size=batch_size,
            image_size=(img_height, img_width),
            shuffle=True,
            seed=seed
        )
    else:
        print("\n[INFO] Không tìm thấy thư mục Validate chuyên biệt. Tự động chia tách động 20% từ Train...")
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            labels="inferred",
            label_mode="int",
            batch_size=batch_size,
            image_size=(img_height, img_width),
            shuffle=True,
            seed=seed,
            validation_split=val_split,
            subset="training"
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            labels="inferred",
            label_mode="int",
            batch_size=batch_size,
            image_size=(img_height, img_width),
            shuffle=True,
            seed=seed,
            validation_split=val_split,
            subset="validation"
        )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="int",
        batch_size=batch_size,
        image_size=(img_height, img_width),
        shuffle=False
    )

    class_names = train_ds.class_names
    num_classes = len(class_names)

    return train_ds, val_ds, test_ds, class_names, num_classes


# =========================================================
# 3. PREPROCESS
# =========================================================
def preprocess_datasets(train_ds, val_ds, test_ds, model_type):
    """
    Tiền xử lý dữ liệu kết hợp Tăng cường Dữ liệu (Data Augmentation) cho tập Train:

    - native:
        chuẩn hóa ảnh về [0, 1] bằng Rescaling(1.0 / 255)
        áp dụng data augmentation cho tập train

    - app:
        chỉ cast float32, vì preprocess_input() sẽ xử lý trong model
        áp dụng data augmentation cho tập train
    """
    AUTOTUNE = tf.data.AUTOTUNE

    # Định nghĩa khối tăng cường dữ liệu ngẫu nhiên cho tập Train
    # Lật ảnh ngang/dọc, xoay góc tối đa 72 độ (0.2), thu phóng ngẫu nhiên 10% (0.1)
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.2),
        tf.keras.layers.RandomZoom(0.1),
    ])

    if model_type == "native":
        normalization_layer = tf.keras.layers.Rescaling(1.0 / 255)

        def preprocess_train(X, y):
            X = tf.cast(X, tf.float32)
            X = normalization_layer(X)
            X = data_augmentation(X, training=True)  # Tăng cường dữ liệu khi train
            return X, y

        def preprocess_val_test(X, y):
            X = tf.cast(X, tf.float32)
            X = normalization_layer(X)
            return X, y

    elif model_type == "app":
        def preprocess_train(X, y):
            X = tf.cast(X, tf.float32)
            X = data_augmentation(X, training=True)  # Tăng cường dữ liệu khi train
            return X, y

        def preprocess_val_test(X, y):
            X = tf.cast(X, tf.float32)
            return X, y

    else:
        raise ValueError(f"model_type không hợp lệ: {model_type}")

    train_ds = train_ds.map(preprocess_train, num_parallel_calls=AUTOTUNE)
    val_ds   = val_ds.map(preprocess_val_test, num_parallel_calls=AUTOTUNE)
    test_ds  = test_ds.map(preprocess_val_test, num_parallel_calls=AUTOTUNE)

    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds   = val_ds.prefetch(buffer_size=AUTOTUNE)
    test_ds  = test_ds.prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, test_ds


# =========================================================
# 3.1 CALCULATE CLASS WEIGHTS FOR IMBALANCE
# =========================================================
def calculate_class_weights(train_dir, class_names):
    """
    Tính toán class weights dựa trên số lượng ảnh để giải quyết mất cân bằng mẫu.
    """
    import numpy as np
    from sklearn.utils.class_weight import compute_class_weight

    y_train = []
    for i, cls in enumerate(class_names):
        cls_path = os.path.join(train_dir, cls)
        if os.path.exists(cls_path):
            num_imgs = len([f for f in os.listdir(cls_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            y_train.extend([i] * num_imgs)

    unique_classes = np.unique(y_train)
    class_weights_arr = compute_class_weight(
        class_weight="balanced",
        classes=unique_classes,
        y=y_train
    )

    class_weights = {int(c): float(w) for c, w in zip(unique_classes, class_weights_arr)}
    return class_weights


# =========================================================
# 4. OPTIMIZER / COMPILE
# =========================================================
def build_optimizer(optimizer_name, learning_rate):
    """
    Tạo optimizer theo tên và learning rate.
    """
    optimizer_name = optimizer_name.lower()

    if optimizer_name == "adam":
        return tf.keras.optimizers.Adam(learning_rate=learning_rate)

    if optimizer_name == "rmsprop":
        return tf.keras.optimizers.RMSprop(learning_rate=learning_rate)

    if optimizer_name == "sgd":
        return tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)

    raise ValueError(f"Optimizer chưa hỗ trợ: {optimizer_name}")


def compile_model(model, optimizer_name, learning_rate):
    """
    Biên dịch mô hình.
    """
    optimizer = build_optimizer(optimizer_name, learning_rate)

    model.compile(
        optimizer=optimizer,
        loss=CONFIG["loss"],
        metrics=["accuracy"]
    )


# =========================================================
# 5. TRAINING HELPERS
# =========================================================
def freeze_backbone_if_possible(model, trainable):
    """
    Với mô hình app, backbone thường là một model lồng bên trong.
    Hàm này cố gắng đặt trainable cho backbone.
    """
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            layer.trainable = trainable


def merge_histories(history_list):
    """
    Ghép nhiều history thành một history chung để tiện vẽ đồ thị.
    """
    merged = defaultdict(list)

    for history in history_list:
        for key, values in history.history.items():
            merged[key].extend(values)

    return SimpleNamespace(history=dict(merged))


def decide_training_mode(model_type, pretrained, model_cfg):
    """
    Chọn chế độ huấn luyện tối ưu:
    - Nếu không sử dụng trọng số pretrained (pretrained=False hoặc native): luôn luôn huấn luyện 1 giai đoạn (single_stage).
    - Nếu sử dụng app + pretrained=True: huấn luyện 2 giai đoạn (two_stage) để fine-tune.
    """
    if not pretrained or model_type == "native":
        return "single_stage"

    if model_type == "app":
        if pretrained:
            return "two_stage"
        return "single_stage"

    raise ValueError(f"model_type không hợp lệ: {model_type}")


def train_single_stage(model, train_ds, val_ds, model_cfg, class_weight=None):
    """
    Huấn luyện 1 giai đoạn.
    """
    optimizer_name = model_cfg.get("optimizer", "adam")
    learning_rate = model_cfg.get("learning_rate", 0.001)
    epochs = model_cfg.get("epochs", 20)

    compile_model(model, optimizer_name, learning_rate)

    print("\n===== HUẤN LUYỆN 1 GIAI ĐOẠN =====")
    print(f"Optimizer     : {optimizer_name}")
    print(f"Learning rate : {learning_rate}")
    print(f"Epochs        : {epochs}")

    history = model.fit(
        train_ds,
        epochs=epochs,
        validation_data=val_ds,
        class_weight=class_weight,
        verbose=1
    )

    return history


def train_two_stage(model, train_ds, val_ds, model_type, model_cfg, class_weight=None):
    """
    Huấn luyện 2 giai đoạn.

    Chỉ thực sự phù hợp cho app + pretrained=True:
    - Stage 1: freeze backbone, train head
    - Stage 2: unfreeze backbone, fine-tune
    """
    # -------------------------------------------------
    # Stage 1
    # -------------------------------------------------
    epoch1 = model_cfg["epoch1"]
    optimizer_stage1 = model_cfg["optimizer_stage1"]
    learning_rate_stage1 = model_cfg["learning_rate_stage1"]

    print("\n===== HUẤN LUYỆN GIAI ĐOẠN 1 =====")
    print("Mục tiêu       : train head trước")
    print(f"Optimizer      : {optimizer_stage1}")
    print(f"Learning rate  : {learning_rate_stage1}")
    print(f"Epochs         : {epoch1}")

    if model_type == "app":
        freeze_backbone_if_possible(model, trainable=False)

    compile_model(model, optimizer_stage1, learning_rate_stage1)

    history1 = model.fit(
        train_ds,
        epochs=epoch1,
        validation_data=val_ds,
        class_weight=class_weight,
        verbose=1
    )

    # -------------------------------------------------
    # Stage 2
    # -------------------------------------------------
    epoch2 = model_cfg["epoch2"]
    optimizer_stage2 = model_cfg["optimizer_stage2"]
    learning_rate_stage2 = model_cfg["learning_rate_stage2"]

    print("\n===== HUẤN LUYỆN GIAI ĐOẠN 2 =====")
    print("Mục tiêu       : fine-tune backbone")
    print(f"Optimizer      : {optimizer_stage2}")
    print(f"Learning rate  : {learning_rate_stage2}")
    print(f"Epochs         : {epoch2}")

    if model_type == "app":
        freeze_backbone_if_possible(model, trainable=True)

    compile_model(model, optimizer_stage2, learning_rate_stage2)

    history2 = model.fit(
        train_ds,
        epochs=epoch2,
        validation_data=val_ds,
        class_weight=class_weight,
        verbose=1
    )

    return merge_histories([history1, history2])


def train_model(model, train_ds, val_ds, class_weight=None):
    """
    Chọn chế độ huấn luyện theo thiết kế thống nhất:
    - native              -> theo config
    - app + pretrained    -> two_stage
    - app + not pretrained-> single_stage
    """
    _, _, model_type, pretrained, model_cfg = get_current_model_config()

    training_mode = decide_training_mode(model_type, pretrained, model_cfg)

    print("\n===== THÔNG TIN TRAINING =====")
    print(f"Model type     : {model_type}")
    print(f"Pretrained     : {pretrained}")
    print(f"Training mode  : {training_mode}")

    if training_mode == "single_stage":
        return train_single_stage(model, train_ds, val_ds, model_cfg, class_weight=class_weight)

    if training_mode == "two_stage":
        return train_two_stage(model, train_ds, val_ds, model_type, model_cfg, class_weight=class_weight)

    raise ValueError(f"training_mode không hợp lệ: {training_mode}")


# =========================================================
# 6. EVALUATE
# =========================================================
def evaluate_model(model, test_ds):
    """
    Đánh giá mô hình bằng model.evaluate().
    """
    start_test_time = time.time()
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=1)
    end_test_time = time.time()

    testing_time = end_test_time - start_test_time

    return test_loss, test_accuracy, testing_time


# =========================================================
# 7. MAIN
# =========================================================
def main():
    # -------------------------------------------------
    # 1. Thư mục gốc project
    # -------------------------------------------------
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # -------------------------------------------------
    # 2. Lấy cấu hình mô hình hiện tại
    # -------------------------------------------------
    model_name, model_file, model_type, pretrained, model_cfg = get_current_model_config()

    # -------------------------------------------------
    # 3. Tạo đường dẫn dữ liệu
    # -------------------------------------------------
    train_dir, val_dir, test_dir = get_paths(base_dir)
    check_data_directories(train_dir, val_dir, test_dir)

    # -------------------------------------------------
    # 4. Đọc dữ liệu
    # -------------------------------------------------
    train_ds, val_ds, test_ds, class_names, num_classes = load_datasets(train_dir, val_dir, test_dir)
    train_ds, val_ds, test_ds = preprocess_datasets(train_ds, val_ds, test_ds, model_type)

    print("\n===== THÔNG TIN DỮ LIỆU =====")
    print("Class names   :", class_names)
    print("Num classes   :", num_classes)
    print("Image size    :", model_cfg["img_size"])
    print("Batch size    :", model_cfg["batch_size"])

    # -------------------------------------------------
    # 5. Xây dựng mô hình
    # -------------------------------------------------
    input_shape = get_input_shape()
    model = build_model(input_shape=input_shape, num_classes=num_classes)

    print("\n===== KIẾN TRÚC MÔ HÌNH =====")
    print(f"Model name    : {model_name}")
    print(f"Model file    : {model_file}")
    print(f"Model type    : {model_type}")
    print(f"Pretrained    : {pretrained}")
    model.summary()

    # -------------------------------------------------
    # 6. Tạo thư mục lưu kết quả
    # -------------------------------------------------
    result_dir = create_result_dir(base_dir, model_name, model_type)
    print(f"\nResult dir    : {result_dir}")

    # -------------------------------------------------
    # 7. Tính toán Class Weights xử lý mất cân bằng mẫu
    # -------------------------------------------------
    print("\n===== TÍNH TOÁN CLASS WEIGHTS =====")
    class_weight = calculate_class_weights(train_dir, class_names)
    print("Class weights tính toán được:")
    for cid, w in class_weight.items():
        print(f"  - Lớp '{class_names[cid]}' (ID {cid}): {w:.4f}")

    # -------------------------------------------------
    # 8. Huấn luyện
    # -------------------------------------------------
    start_train_time = time.time()
    history = train_model(model, train_ds, val_ds, class_weight=class_weight)
    end_train_time = time.time()
    training_time = end_train_time - start_train_time

    # -------------------------------------------------
    # 8. Đánh giá bằng evaluate
    # -------------------------------------------------
    test_loss, test_accuracy, testing_time = evaluate_model(model, test_ds)

    # -------------------------------------------------
    # 9. Dự đoán trên tập test
    # -------------------------------------------------
    y_true, y_pred, inference_time = predict_on_dataset(model, test_ds)

    # -------------------------------------------------
    # 10. Tính các độ đo
    # -------------------------------------------------
    accuracy, precision_macro, recall_macro, f1_macro = compute_metrics(y_true, y_pred)

    # -------------------------------------------------
    # 11. Lưu báo cáo
    # -------------------------------------------------
    if CONFIG["result"]["save_report"]:
        report_path = save_full_report(
            result_dir=result_dir,
            class_names=class_names,
            y_true=y_true,
            y_pred=y_pred,
            model_name=model_name,
            model=model,
            history=history,
            test_loss=test_loss,
            test_accuracy=test_accuracy,
            accuracy=accuracy,
            precision_macro=precision_macro,
            recall_macro=recall_macro,
            f1_macro=f1_macro,
            training_time=training_time,
            testing_time=testing_time,
            inference_time=inference_time
        )
        print(f"\nĐã lưu report tại: {report_path}")

    # -------------------------------------------------
    # 12. Vẽ và lưu hình
    # -------------------------------------------------
    fig_cm = plot_confusion_matrix(y_true, y_pred, class_names)
    fig_loss, fig_acc = plot_training_history(history)

    if CONFIG["result"]["save_plots"]:
        loss_path, acc_path, cm_path = save_plots(result_dir, fig_loss, fig_acc, fig_cm)
        print(f"Đã lưu loss plot     : {loss_path}")
        print(f"Đã lưu accuracy plot : {acc_path}")
        print(f"Đã lưu confusion mat : {cm_path}")

    plt.show()


if __name__ == "__main__":
    main()