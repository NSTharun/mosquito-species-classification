import numpy as np
import tensorflow as tf
import os
import glob
import matplotlib.pyplot as plt
from src.models.gan import DCGAN
import time

# Configuration
DATA_DIR = "data/processed"
EPOCHS = 50
BATCH_SIZE = 32
SAMPLE_INTERVAL = 10
LATENT_DIM = 100

def load_data():
    files = glob.glob(os.path.join(DATA_DIR, "*", "*.npy"))
    if not files:
        print("No processed data found! Run preprocessing first.")
        return np.array([])
        
    data = []
    for f in files:
        img = np.load(f)
        img = np.expand_dims(img, axis=-1) # Add channel dim
        data.append(img)
    
    return np.array(data)

def train():
    # Load data
    X_train = load_data()
    print(f"Loaded training data shape: {X_train.shape}")
    
    if len(X_train) == 0:
        return

    # Initialize GAN
    gan = DCGAN(img_shape=(128, 128, 1), latent_dim=LATENT_DIM)
    
    # Adversarial ground truths
    valid = np.ones((BATCH_SIZE, 1))
    fake = np.zeros((BATCH_SIZE, 1))
    
    os.makedirs("data/generated", exist_ok=True)
    
    for epoch in range(EPOCHS):
        # ---------------------
        #  Train Discriminator
        # ---------------------
        idx = np.random.randint(0, X_train.shape[0], BATCH_SIZE)
        imgs = X_train[idx]
        
        noise = np.random.normal(0, 1, (BATCH_SIZE, LATENT_DIM))
        gen_imgs = gan.generator.predict(noise)
        
        # Train on real and fake
        d_loss_real = gan.discriminator.train_on_batch(imgs, valid)
        d_loss_fake = gan.discriminator.train_on_batch(gen_imgs, fake)
        d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)
        
        # ---------------------
        #  Train Generator
        # ---------------------
        noise = np.random.normal(0, 1, (BATCH_SIZE, LATENT_DIM))
        g_loss = gan.combined.train_on_batch(noise, valid)
        
        # Print progress
        if epoch % 5 == 0:
            print(f"{epoch}/{EPOCHS} [D loss: {d_loss[0]}, acc.: {100*d_loss[1]}%] [G loss: {g_loss}]")
            
        # If at save interval, save generated image samples
        if epoch % SAMPLE_INTERVAL == 0:
            save_imgs(gan, epoch)

def save_imgs(gan, epoch):
    r, c = 2, 2
    noise = np.random.normal(0, 1, (r * c, LATENT_DIM))
    gen_imgs = gan.generator.predict(noise)
    
    # Rescale images 0 - 1
    gen_imgs = 0.5 * gen_imgs + 0.5
    
    fig, axs = plt.subplots(r, c)
    cnt = 0
    for i in range(r):
        for j in range(c):
            axs[i,j].imshow(gen_imgs[cnt, :,:,0], cmap='viridis')
            axs[i,j].axis('off')
            cnt += 1
    fig.savefig(f"data/generated/gan_generated_{epoch}.png")
    plt.close()

if __name__ == "__main__":
    train()
