import numpy as np
import tensorflow as tf
import os
import glob
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Configuration
DATA_DIR = "data/processed"
MODEL_PATH = "src/models/mosquito_classifier.h5"

SPECIES_MAP = {
    "Aedes_aegypti": 0,
    "Anopheles_gambiae": 1,
    "Culex_quinquefasciatus": 2
}
CLASS_NAMES = list(SPECIES_MAP.keys())

def load_data():
    X = []
    y = []
    for species, label in SPECIES_MAP.items():
        files = glob.glob(os.path.join(DATA_DIR, species, "*.npy"))
        # Load all (in real scenario, we should have a separate test set folder)
        for f in files:
            img = np.load(f)
            img = np.expand_dims(img, axis=-1)
            X.append(img)
            y.append(label)
    return np.array(X), np.array(y)

def evaluate():
    if not os.path.exists(MODEL_PATH):
        print(f"Model not found at {MODEL_PATH}. Train it first.")
        return

    model = tf.keras.models.load_model(MODEL_PATH)
    X, y = load_data()
    
    if len(X) == 0:
        print("No data found.")
        return

    y_pred = model.predict(X)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    print("\nClassification Report:")
    print(classification_report(y, y_pred_classes, target_names=CLASS_NAMES))
    
    cm = confusion_matrix(y, y_pred_classes)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.savefig('notebooks/confusion_matrix.png')
    print("Confusion matrix saved to notebooks/confusion_matrix.png")

if __name__ == "__main__":
    evaluate()
