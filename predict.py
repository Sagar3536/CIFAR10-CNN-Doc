import tensorflow as tf
import numpy as np

print("Loading model...")
model = tf.keras.models.load_model("cnn_model.h5")

print("Model loaded successfully!")

# dummy input (same shape as CIFAR10)
sample = np.random.rand(1,32,32,3)

pred = model.predict(sample)
print("Prediction class:", pred.argmax())