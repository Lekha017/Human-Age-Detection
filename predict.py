import numpy as np
from tensorflow.keras.models import load_model
from preprocess import preprocess_image
from utils import AGE_GROUP_LABELS

img = preprocess_image("test.jpg")
img = np.expand_dims(img, axis=0)

group_model = load_model("models/age_group_model.h5")
age_model = load_model("models/age_regression_model.h5")

group = group_model.predict(img)
age = age_model.predict(img)

print("Predicted Age Group:", AGE_GROUP_LABELS[np.argmax(group)])
print("Predicted Exact Age:", int(age[0][0]))
