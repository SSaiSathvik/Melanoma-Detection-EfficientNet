"""Train, evaluate or run a single-image research prediction."""
import argparse
import os
from pathlib import Path

from prepare import verify_counts

os.environ["TF_USE_LEGACY_KERAS"] = "1"
import numpy as np
import tensorflow as tf
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, RocCurveDisplay, PrecisionRecallDisplay)
from sklearn.utils.class_weight import compute_class_weight

CLASSES = ["Melanoma", "Non Melanoma"]
SIZES = {"B0": 224, "B1": 240, "B2": 260}


def dataset(folder, side, training=False):
    ds = tf.keras.utils.image_dataset_from_directory(
        folder, class_names=CLASSES, image_size=(side, side), batch_size=32,
        label_mode="binary", shuffle=training, seed=42)
    if {Path(p).relative_to(folder).parts[0] for p in ds.file_paths} != set(CLASSES):
        raise ValueError(f"Both classes must contain images in {folder}")
    return ds


def build(variant, weights="imagenet"):
    size = SIZES[variant]
    shape = (size, size, 3)
    factory = getattr(tf.keras.applications, "EfficientNet" + variant)
    backbone = factory(include_top=False, weights=weights, input_shape=shape)
    backbone.trainable = False
    inputs = tf.keras.Input(shape=shape)
    # EfficientNet includes input rescaling. Keep batch norm statistics fixed.
    x = backbone(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    for width, rate in [(256, .5), (128, .4), (128, .4), (64, .3),
                        (64, .3), (32, .2), (32, .2)]:
        x = tf.keras.layers.Dense(width, activation="swish")(x)
        x = tf.keras.layers.Dropout(rate)(x)
    return tf.keras.Model(inputs, tf.keras.layers.Dense(1, activation="sigmoid")(x)), backbone


def train(root, variant, out):
    tf.keras.utils.set_random_seed(42)
    data = dataset(root / "train", SIZES[variant], True)
    val = dataset(root / "val", SIZES[variant])
    verify_counts(len(data.file_paths), len(val.file_paths))
    labels = [CLASSES.index(Path(p).relative_to(root / "train").parts[0])
              for p in data.file_paths]
    weights = compute_class_weight("balanced", classes=np.arange(2), y=np.array(labels))
    model, backbone = build(variant)
    out.mkdir(parents=True, exist_ok=False)
    cb = tf.keras.callbacks
    checkpoint = cb.ModelCheckpoint(str(out / "best.keras"), monitor="val_auc",
                                    mode="max", save_best_only=True)
    for phase, epochs, rate in [("head", 5, 1e-4), ("fine", 15, 1e-5)]:
        backbone.trainable = phase == "fine"
        model.compile(tf.keras.optimizers.Adam(rate), "binary_crossentropy",
                      metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
        callbacks = [checkpoint, cb.CSVLogger(str(out / (phase + ".csv"))),
                     cb.ReduceLROnPlateau(monitor="val_auc", mode="max",
                                         factor=.3, patience=3),
                     cb.EarlyStopping(monitor="val_auc", mode="max",
                                      patience=6, restore_best_weights=True)]
        model.fit(data.prefetch(tf.data.AUTOTUNE), validation_data=val,
                  epochs=epochs, class_weight=dict(enumerate(weights)), callbacks=callbacks)


def evaluate(model, folder, out):
    if folder.resolve().name != "test":
        raise ValueError("Use the separate test directory for final evaluation")
    import matplotlib.pyplot as plt
    ds = dataset(folder, model.input_shape[1])
    labels = np.concatenate([y.numpy().ravel() for _, y in ds]).astype(int)
    scores = model.predict(ds, verbose=0).ravel()
    predicted = (scores > .5).astype(int)
    truth, melanoma = 1 - labels, 1 - scores
    report = classification_report(labels, predicted, target_names=CLASSES,
                                   digits=4, zero_division=0)
    report += f"\nConfusion Matrix:\n{confusion_matrix(labels, predicted)}\n"
    report += f"ROC AUC: {roc_auc_score(truth, melanoma):.4f}\n"
    out.mkdir(parents=True, exist_ok=False)
    (out / "report.txt").write_text(report)
    print(report)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for display, ax in zip([RocCurveDisplay, PrecisionRecallDisplay], axes):
        display.from_predictions(truth, melanoma, name="Melanoma", ax=ax)
    fig.savefig(out / "curves.png")
    plt.close(fig)


def predict(model, path):
    image = tf.keras.utils.load_img(path, target_size=model.input_shape[1:3],
                                    interpolation="bilinear")
    score = float(model(np.array(image, dtype=np.float32)[None], training=False)[0, 0])
    print(f"Research only | melanoma score {1-score:.4f} | class {CLASSES[int(score > .5)]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="task", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("root", type=Path)
    fit.add_argument("variant", choices=SIZES)
    fit.add_argument("out", type=Path)
    for name in ("evaluate", "predict"):
        cmd = commands.add_parser(name)
        cmd.add_argument("checkpoint")
        cmd.add_argument("path", type=Path)
        if name == "evaluate":
            cmd.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.task == "train":
        train(args.root, args.variant, args.out)
    else:
        net = tf.keras.models.load_model(args.checkpoint, compile=False)
        if args.task == "evaluate":
            evaluate(net, args.path, args.out)
        else:
            predict(net, args.path)
