CONFIG = {
    # --------------------------------------------------
    # 1. Cấu hình dữ liệu chung
    # --------------------------------------------------
    "dataset": {
        "root_dir": "dataset",
        "train_dir": "Train",
        "val_dir": "Validate",
        "test_dir": "Test",
        "val_split": 0.2,
        "seed": 123
    },

    # --------------------------------------------------
    # 2. Chọn mô hình đang chạy
    # --------------------------------------------------
    "model": {
        "name": "densenet",
        "file": "densenet",      # lenet, vgg, resnet, densenet, mobilenetv1, mobilenetv2
        "type": "app",              # native | app
        "pretrained": True          # True - app /False - native
    },

    # --------------------------------------------------
    # 3. Cấu hình riêng cho từng mô hình
    # --------------------------------------------------
    "models": {
        "lenet": {
            "display_name": "LeNet",
            "img_size": (64, 64),
            "batch_size": 32,

            "training_mode": "single_stage",
            "epochs": 30,

            "optimizer": "rmsprop",
            "learning_rate": 0.001,

            "trainable_base": False,
            "alpha": 1.0
        },

        "vgg": {
            "display_name": "VGG16",
            "img_size": (224, 224),
            "batch_size": 32,

            "training_mode": "two_stage",

            # single-stage
            "epochs": 20,
            "optimizer": "adam",
            "learning_rate": 0.001,

            # two-stage
            "epoch1": 10,
            "epoch2": 5,
            "optimizer_stage1": "adam",
            "optimizer_stage2": "adam",
            "learning_rate_stage1": 0.001,
            "learning_rate_stage2": 0.0001,

            "trainable_base": False,
            "alpha": 1.0
        },

        "resnet": {
            "display_name": "ResNet50",
            "img_size": (224, 224),
            "batch_size": 32,

            "training_mode": "two_stage",

            # single-stage
            "epochs": 20,
            "optimizer": "adam",
            "learning_rate": 0.001,

            # two-stage
            "epoch1": 10,
            "epoch2": 5,
            "optimizer_stage1": "adam",
            "optimizer_stage2": "adam",
            "learning_rate_stage1": 0.001,
            "learning_rate_stage2": 0.0001,

            "trainable_base": False,
            "alpha": 1.0
        },

        "densenet": {
            "display_name": "DenseNet121",
            "img_size": (224, 224),
            "batch_size": 32,

            "training_mode": "two_stage",

            # single-stage
            "epochs": 20,
            "optimizer": "adam",
            "learning_rate": 0.001,

            # two-stage
            "epoch1": 10,
            "epoch2": 5,
            "optimizer_stage1": "adam",
            "optimizer_stage2": "adam",
            "learning_rate_stage1": 0.001,
            "learning_rate_stage2": 0.0001,

            "trainable_base": False,
            "alpha": 1.0
        },

        "mobilenetv1": {
            "display_name": "MobileNetV1",
            "img_size": (224, 224),
            "batch_size": 32,

            "training_mode": "two_stage",

            # single-stage
            "epochs": 20,
            "optimizer": "adam",
            "learning_rate": 0.001,

            # two-stage
            "epoch1": 10,
            "epoch2": 5,
            "optimizer_stage1": "adam",
            "optimizer_stage2": "adam",
            "learning_rate_stage1": 0.001,
            "learning_rate_stage2": 0.0001,

            "trainable_base": False,
            "alpha": 1.0
        },

        "mobilenetv2": {
            "display_name": "MobileNetV2",
            "img_size": (224, 224),
            "batch_size": 32,

            "training_mode": "two_stage",

            # single-stage
            "epochs": 20,
            "optimizer": "adam",
            "learning_rate": 0.001,

            # two-stage
            "epoch1": 10,
            "epoch2": 5,
            "optimizer_stage1": "adam",
            "optimizer_stage2": "adam",
            "learning_rate_stage1": 0.001,
            "learning_rate_stage2": 0.0001,

            "trainable_base": False,
            "alpha": 1.0
        }
    },

    # --------------------------------------------------
    # 4. Loss chung
    # --------------------------------------------------
    "loss": "sparse_categorical_crossentropy",

    # --------------------------------------------------
    # 5. Lưu kết quả
    # --------------------------------------------------
    "result": {
        "root_dir": "results",
        "save_plots": True,
        "save_report": True
    }
}