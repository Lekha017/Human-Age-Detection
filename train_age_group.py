import os
import numpy as np
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.utils import to_categorical
from preprocess import preprocess_image
from utils import get_age_group

DATA_DIR = "data/UTKFace"

X, y = [], []

for file in os.listdir(DATA_DIR):
    if file.endswith(".jpg"):
        age = int(file.split("_")[0])
        img = preprocess_image(os.path.join(DATA_DIR, file))
        if img is not None:
            X.append(img)
            y.append(get_age_group(age))

X = np.array(X)
y = to_categorical(y, num_classes=4)

base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224,224,3))
base_model.trainable = False

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(128, activation="relu"),
    Dense(4, activation="softmax")
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

model.fit(X, y, epochs=10, batch_size=16, validation_split=0.2)

os.makedirs("models", exist_ok=True)
model.save("models/age_group_model.h5")
print("Age group model saved")
