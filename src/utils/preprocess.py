import librosa
import numpy as np
import os
import glob
from tqdm import tqdm

# Configuration
INPUT_DIR = "data/raw"
OUTPUT_DIR = "data/processed"
IMG_SIZE = (128, 128)  # Target size for the spectrogram
SR = 8000
HOP_LENGTH = 256
N_FFT = 1024

def audio_to_melspectrogram(file_path):
    try:
        y, _ = librosa.load(file_path, sr=SR)
        # Normalize audio
        if len(y) == 0:
            return None
            
        # Compute Mel Spectrogram
        S = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=IMG_SIZE[0])
        S_dB = librosa.power_to_db(S, ref=np.max)
        
        # Resize/Crop to fixed width (IMG_SIZE[1])
        # If shorter, pad with zeros
        if S_dB.shape[1] < IMG_SIZE[1]:
            pad_width = IMG_SIZE[1] - S_dB.shape[1]
            S_dB = np.pad(S_dB, ((0, 0), (0, pad_width)), mode='constant')
        else:
            S_dB = S_dB[:, :IMG_SIZE[1]]
            
        # Normalize to [-1, 1] for GAN
        S_norm = (S_dB - S_dB.min()) / (S_dB.max() - S_dB.min())
        S_norm = S_norm * 2 - 1
        
        return S_norm
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

def process_dataset():
    species_dirs = [d for d in os.listdir(INPUT_DIR) if os.path.isdir(os.path.join(INPUT_DIR, d))]
    
    for species in species_dirs:
        print(f"Processing {species}...")
        input_species_dir = os.path.join(INPUT_DIR, species)
        output_species_dir = os.path.join(OUTPUT_DIR, species)
        os.makedirs(output_species_dir, exist_ok=True)
        
        files = glob.glob(os.path.join(input_species_dir, "*.wav"))
        
        for f in tqdm(files):
            spec = audio_to_melspectrogram(f)
            if spec is not None:
                # Save as .npy
                basename = os.path.basename(f).replace(".wav", ".npy")
                save_path = os.path.join(output_species_dir, basename)
                np.save(save_path, spec)

if __name__ == "__main__":
    process_dataset()
