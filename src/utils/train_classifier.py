import numpy as np
import tensorflow as tf
import os
import glob
from sklearn.model_selection import train_test_split
from src.models.classifier import build_classifier
from src.models.gan import DCGAN  # To load generator for augmentation if needed

# Configuration
DATA_DIR = "data/processed"
MODEL_SAVE_PATH = "src/models/mosquito_classifier.h5"
BATCH_SIZE = 32
EPOCHS = 20
AUGMENT_WITH_GAN = True

SPECIES_MAP = {
    "Aedes_aegypti": 0,
    "Anopheles_gambiae": 1,
    "Culex_quinquefasciatus": 2
}

def load_data():
    X = []
    y = []
    
    for species, label in SPECIES_MAP.items():
        files = glob.glob(os.path.join(DATA_DIR, species, "*.npy"))
        for f in files:
            img = np.load(f)
            img = np.expand_dims(img, axis=-1)
            X.append(img)
            y.append(label)
            
    return np.array(X), np.array(y)

def generate_synthetic_data(count_per_class=100):
    # This is a placeholder. In a real scenario, you'd load the trained generator weights
    # and generate specific classes. Conditional GANs are better for class-specific generation.
    # For standard GAN (unconditional), we can't easily specify class without training separate GANs.
    # Assuming we trained separate GANs or a cGAN, we'd generate here.
    # For this demo, we'll skip complex augmentation logic and just comment it out.
    print("Synthetic data generation skipped for simplicity in this demo.")
    return np.array([]), np.array([]) 

def train():
    X, y = load_data()
    print(f"Loaded {len(X)} samples.")
    
    if len(X) == 0:
        print("No data found. Run preprocessing first.")
        return

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Build Model
    model = build_classifier(input_shape=(128, 128, 1), num_classes=len(SPECIES_MAP))
    model.summary()
    
    # Train
    history = model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_data=(X_test, y_test))
    
    # Save
    model.save(MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train()
