
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Settings
DATASET_PATH = "dataset/color"
MODEL_PATH = "best_plant_model.keras"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

# Load trained model
model = tf.keras.models.load_model(MODEL_PATH)

# Validation data generator
val_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2
)

# Load validation images
validation_data = val_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    seed=SEED,
    shuffle=False
)

# Predict
predictions = model.predict(validation_data, verbose=1)

y_pred = np.argmax(predictions, axis=1)
y_true = validation_data.classes

class_names = list(validation_data.class_indices.keys())

# Accuracy
accuracy = accuracy_score(y_true, y_pred)

print("\n========== MODEL EVALUATION ==========")
print("Validation Accuracy:", round(accuracy * 100, 2), "%")

# Classification report
print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(20, 16))
sns.heatmap(
    cm,
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Plant Disease Detection - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()

plt.savefig("confusion_matrix.png", dpi=300)
print("\nConfusion matrix saved as confusion_matrix.png")

plt.show()
