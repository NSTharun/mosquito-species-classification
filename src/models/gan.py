import tensorflow as tf
from tensorflow.keras import layers, models

class DCGAN:
    def __init__(self, img_shape=(128, 128, 1), latent_dim=100):
        self.img_shape = img_shape
        self.latent_dim = latent_dim
        self.optimizer = tf.keras.optimizers.Adam(0.0002, 0.5)
        
        self.discriminator = self.build_discriminator()
        self.discriminator.compile(loss='binary_crossentropy', optimizer=self.optimizer, metrics=['accuracy'])
        
        self.generator = self.build_generator()
        
        # Combined GAN model
        z = layers.Input(shape=(self.latent_dim,))
        img = self.generator(z)
        self.discriminator.trainable = False
        validity = self.discriminator(img)
        
        self.combined = models.Model(z, validity)
        self.combined.compile(loss='binary_crossentropy', optimizer=self.optimizer)

    def build_generator(self):
        model = models.Sequential()
        n_nodes = 128 * 8 * 8  # Start with 8x8 feature map
        model.add(layers.Dense(n_nodes, input_dim=self.latent_dim))
        model.add(layers.LeakyReLU(alpha=0.2))
        model.add(layers.Reshape((8, 8, 128)))
        
        # Upsample to 16x16
        model.add(layers.Conv2DTranspose(128, (4,4), strides=(2,2), padding='same'))
        model.add(layers.LeakyReLU(alpha=0.2))
        
        # Upsample to 32x32
        model.add(layers.Conv2DTranspose(128, (4,4), strides=(2,2), padding='same'))
        model.add(layers.LeakyReLU(alpha=0.2))
        
        # Upsample to 64x64
        model.add(layers.Conv2DTranspose(128, (4,4), strides=(2,2), padding='same'))
        model.add(layers.LeakyReLU(alpha=0.2))
        
        # Upsample to 128x128
        model.add(layers.Conv2DTranspose(128, (4,4), strides=(2,2), padding='same'))
        model.add(layers.LeakyReLU(alpha=0.2))
        
        # Output layer
        model.add(layers.Conv2D(1, (7,7), activation='tanh', padding='same'))
        
        return model

    def build_discriminator(self):
        model = models.Sequential()
        
        model.add(layers.Conv2D(64, (3,3), strides=(2,2), padding='same', input_shape=self.img_shape))
        model.add(layers.LeakyReLU(alpha=0.2))
        model.add(layers.Dropout(0.4))
        
        model.add(layers.Conv2D(128, (3,3), strides=(2,2), padding='same'))
        model.add(layers.LeakyReLU(alpha=0.2))
        model.add(layers.Dropout(0.4))
        
        model.add(layers.Conv2D(128, (3,3), strides=(2,2), padding='same'))
        model.add(layers.LeakyReLU(alpha=0.2))
        model.add(layers.Dropout(0.4))
        
        model.add(layers.Flatten())
        model.add(layers.Dense(1, activation='sigmoid'))
        
        return model
