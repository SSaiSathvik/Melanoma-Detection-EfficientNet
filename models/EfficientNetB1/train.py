"""Original B1 experiment. The historical test_dir is validation data used for model selection."""
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# ==============================
# PATHS
# ==============================

train_dir = "data/train"
test_dir = "data/val"

save_dir = "runs/original/B1"
os.makedirs(save_dir, exist_ok=True)

best_model_path  = os.path.join(save_dir, "best_efficientnetB1.keras")
final_model_path = os.path.join(save_dir, "final_efficientnetB1.keras")
plot_path        = os.path.join(save_dir, "training_plot.png")
report_path      = os.path.join(save_dir, "classification_report.txt")
metrics_path     = os.path.join(save_dir, "final_metrics.txt")

# ==============================
# PARAMETERS
# ==============================

IMG_SIZE   = (240, 240)   # EfficientNetB1 default
BATCH_SIZE = 32

# ==============================
# DATASET
# ==============================

train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    train_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    test_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

class_names = train_ds.class_names
print("Classes:", class_names)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
test_ds  = test_ds.prefetch(AUTOTUNE)

# ==============================
# CLASS WEIGHTS (IMBALANCE FIX)
# ==============================

y_train = np.concatenate([y.numpy() for _, y in train_ds], axis=0).flatten()

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.array([0., 1.]),
    y=y_train
)

class_weights = {
    0: float(class_weights[0]),
    1: float(class_weights[1])
}

print("Class weights:", class_weights)

# ==============================
# MODEL
# ==============================

base_model = tf.keras.applications.EfficientNetB1(
    weights="imagenet",
    include_top=False,
    input_shape=(240, 240, 3)
)

base_model.trainable = False   # 🔒 frozen backbone

inputs = tf.keras.Input(shape=(240, 240, 3))
x = tf.keras.applications.efficientnet.preprocess_input(inputs)
x = base_model(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.BatchNormalization()(x)

# 🔹 Multiple dense layers
x = tf.keras.layers.Dense(256, activation="swish")(x)
x = tf.keras.layers.Dropout(0.5)(x)

x = tf.keras.layers.Dense(128, activation="swish")(x)
x = tf.keras.layers.Dropout(0.4)(x)

x = tf.keras.layers.Dense(128, activation="swish")(x)
x = tf.keras.layers.Dropout(0.4)(x)

x = tf.keras.layers.Dense(64, activation="swish")(x)
x = tf.keras.layers.Dropout(0.3)(x)

x = tf.keras.layers.Dense(64, activation="swish")(x)
x = tf.keras.layers.Dropout(0.3)(x)

x = tf.keras.layers.Dense(32, activation="swish")(x)
x = tf.keras.layers.Dropout(0.2)(x)

x = tf.keras.layers.Dense(32, activation="swish")(x)
x = tf.keras.layers.Dropout(0.2)(x)

outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)

model = tf.keras.Model(inputs, outputs)

# ==============================
# COMPILE — PHASE 1 (FROZEN)
# ==============================

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.AUC(name="auc"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

print("Model compiled successfully.")

# ==============================
# CALLBACKS
# ==============================

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        best_model_path,
        monitor="val_auc",
        mode="max",
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_auc",
        factor=0.3,
        patience=3,
        mode="max",
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_auc",
        patience=6,
        mode="max",
        restore_best_weights=True,
        verbose=1
    )
]

# ==============================
# TRAINING — PHASE 1
# ==============================

history1 = model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=5,
    class_weight=class_weights,
    callbacks=callbacks
)

# ==============================
# TRAINING — PHASE 2 (FINE TUNE)
# ==============================

base_model.trainable = True   # 🔓 unfreeze backbone

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.AUC(name="auc"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

history2 = model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=15,
    class_weight=class_weights,
    callbacks=callbacks
)

# ==============================
# SAVE FINAL MODEL
# ==============================

model.save(final_model_path)
print("Final model saved.")

# ==============================
# EVALUATION
# ==============================

best_model = tf.keras.models.load_model(best_model_path)

y_true  = np.concatenate([y.numpy() for _, y in test_ds], axis=0).flatten()
y_probs = best_model.predict(test_ds).flatten()
y_pred  = (y_probs > 0.5).astype(int)

report = classification_report(y_true, y_pred, target_names=class_names)
cm = confusion_matrix(y_true, y_pred)

accuracy  = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall    = recall_score(y_true, y_pred, zero_division=0)
f1        = f1_score(y_true, y_pred, zero_division=0)
auc       = roc_auc_score(y_true, y_probs)

print("\nClassification Report:\n", report)
print("\nConfusion Matrix:\n", cm)

print("\nFinal Metrics (Threshold = 0.5)")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-score  : {f1:.4f}")
print(f"AUC       : {auc:.4f}")

with open(report_path, "w") as f:
    f.write(report)
    f.write("\n\nConfusion Matrix:\n")
    f.write(str(cm))

with open(metrics_path, "w") as f:
    f.write(f"Accuracy  : {accuracy:.4f}\n")
    f.write(f"Precision : {precision:.4f}\n")
    f.write(f"Recall    : {recall:.4f}\n")
    f.write(f"F1-score  : {f1:.4f}\n")
    f.write(f"AUC       : {auc:.4f}\n")

# ==============================
# TRAINING PLOT
# ==============================

plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(history1.history["auc"] + history2.history["auc"])
plt.plot(history1.history["val_auc"] + history2.history["val_auc"])
plt.title("AUC")
plt.legend(["Train", "Validation"])

plt.subplot(1,2,2)
plt.plot(history1.history["loss"] + history2.history["loss"])
plt.plot(history1.history["val_loss"] + history2.history["val_loss"])
plt.title("Loss")
plt.legend(["Train", "Validation"])

plt.savefig(plot_path)
plt.close()

print("Training plot saved.")
print("All outputs saved in:", save_dir)