import os
import json
import random
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ================= REPRODUCIBILITY =================
SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# ================= SETTINGS =================
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 25
DATASET_PATH = "dataset"
SAVE_DIR = "saved_models"

os.makedirs(SAVE_DIR, exist_ok=True)

print("TensorFlow version:", tf.__version__)

# ================= DATA GENERATOR =================
datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    subset="training",
    class_mode="categorical",
    shuffle=True,
    seed=SEED
)

val_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    subset="validation",
    class_mode="categorical",
    seed=SEED
)

# ================= SAVE CLASS INDICES =================
class_indices = train_data.class_indices

with open("class_indices.json", "w") as f:
    json.dump(class_indices, f)

print("CLASS INDICES:", class_indices)

# ================= BASE MODEL (TRANSFER LEARNING) =================
base_model = keras.applications.MobileNetV2(
    include_top=False,
    weights="imagenet",
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Freeze most layers
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Unfreeze last layers for fine-tuning
for layer in base_model.layers[-30:]:
    layer.trainable = True

# ================= CUSTOM CLASSIFIER =================
x = base_model.output
x = keras.layers.GlobalAveragePooling2D()(x)
x = keras.layers.BatchNormalization()(x)
x = keras.layers.Dense(256, activation="relu")(x)
x = keras.layers.Dropout(0.5)(x)

outputs = keras.layers.Dense(len(class_indices), activation="softmax")(x)

model = keras.Model(inputs=base_model.input, outputs=outputs)

# ================= COMPILE =================
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.0001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ================= CALLBACKS =================
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=6,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    os.path.join(SAVE_DIR, "best_model.keras"),
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.3,
    patience=3,
    min_lr=1e-6,
    verbose=1
)

# ================= TRAIN =================
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=[early_stop, checkpoint, reduce_lr]
)

# ================= SAVE FINAL MODEL =================
model.save(os.path.join(SAVE_DIR, "final_model.keras"))

print("MODEL SAVED → saved_models/final_model.keras")