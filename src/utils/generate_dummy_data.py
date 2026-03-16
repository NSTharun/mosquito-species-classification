import numpy as np
import soundfile as sf
import os
import random

# Configuration
OUTPUT_DIR = "data/raw"
NUM_SAMPLES_PER_CLASS = 50
DURATION = 2.0  # seconds
SR = 8000  # Sample rate (standard for wingbeats)

# Define species and their characteristic wingbeat frequencies (approximate)
SPECIES = {
    "Aedes_aegypti": 550,  # Hz
    "Anopheles_gambiae": 450,
    "Culex_quinquefasciatus": 350
}

os.makedirs(OUTPUT_DIR, exist_ok=True)

def generate_wingbeat(freq, duration, sr):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # Fundamental frequency
    audio = 0.5 * np.sin(2 * np.pi * freq * t)
    # Add harmonics
    audio += 0.2 * np.sin(2 * np.pi * 2 * freq * t)
    audio += 0.1 * np.sin(2 * np.pi * 3 * freq * t)
    # Add noise
    noise = np.random.normal(0, 0.05, audio.shape)
    audio += noise
    return audio

print(f"Generating synthetic dataset in {OUTPUT_DIR}...")

for species, freq in SPECIES.items():
    species_dir = os.path.join(OUTPUT_DIR, species)
    os.makedirs(species_dir, exist_ok=True)
    
    for i in range(NUM_SAMPLES_PER_CLASS):
        # vary frequency slightly for realism
        f_real = freq + random.uniform(-20, 20)
        audio = generate_wingbeat(f_real, DURATION, SR)
        
        filename = os.path.join(species_dir, f"{species}_{i:03d}.wav")
        sf.write(filename, audio, SR)

print("Dataset generation complete!")
