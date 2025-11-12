import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing import image

# -------------------------------
# 1. Advanced Preprocessing (no OpenCV)
# -------------------------------
def denoise_tf(img):
    """
    Simple smoothing using TensorFlow average pooling.
    Input: img (H,W,3) with values ~0..255
    Output: smoothed image (H,W,3) float32
    """
    x = img.astype(np.float32)
    x = np.expand_dims(x, axis=0)                 # shape: (1,H,W,3)
    x_tf = tf.convert_to_tensor(x, dtype=tf.float32)
    # ksize and strides for NHWC: [1, kH, kW, 1]
    x_tf = tf.nn.avg_pool(x_tf, ksize=[1,3,3,1], strides=[1,1,1,1], padding='SAME')
    return x_tf.numpy()[0]

def contrast_stretch(img):
    """
    Contrast stretching (simple histogram-like enhancement).
    Clips image between 2nd and 98th percentiles and rescales to 0..255.
    """
    x = img.astype(np.float32)
    p2 = np.percentile(x, 2)
    p98 = np.percentile(x, 98)
    # avoid division by zero
    denom = (p98 - p2) if (p98 - p2) > 1e-5 else 1.0
    x = (x - p2) * (255.0 / denom)
    x = np.clip(x, 0, 255)
    return x

def preprocessing_function(img):
    """
    This function will be passed to ImageDataGenerator.
    It expects 'img' as a NumPy array with values in ~0..255 (Keras behavior).
    We denoise, enhance contrast, then scale to 0..1 for the model.
    """
    # Ensure float
    img = img.astype(np.float32)
    img = denoise_tf(img)
    img = contrast_stretch(img)
    img = img / 255.0
    return img

# -------------------------------
# 2. Data Preprocessing with enhancement
# -------------------------------
datagen = ImageDataGenerator(preprocessing_function=preprocessing_function)

train_dir = "dataset/train"
test_dir = "dataset/test"

train_data = datagen.flow_from_directory(train_dir,
                                         target_size=(128,128),
                                         batch_size=32,
                                         class_mode="categorical",
                                         shuffle=True)

test_data = datagen.flow_from_directory(test_dir,
                                        target_size=(128,128),
                                        batch_size=32,
                                        class_mode="categorical",
                                        shuffle=False)

# -------------------------------
# 3. Build CNN Model (unchanged)
# -------------------------------
model = Sequential([
    Conv2D(32, (3,3), activation="relu", input_shape=(128,128,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation="relu"),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(train_data.num_classes, activation="softmax")
])

model.compile(optimizer=Adam(learning_rate=0.001),
              loss="categorical_crossentropy",
              metrics=["accuracy"])

# -------------------------------
# 4. Training
# -------------------------------
history = model.fit(train_data,
                    validation_data=test_data,
                    epochs=10)

# -------------------------------
# 5. Evaluation
# -------------------------------
loss, acc = model.evaluate(test_data)
print(f"✅ Test Accuracy: {acc*100:.2f}%")

# -------------------------------
# 6. Prediction & Visualization
# -------------------------------
classes = list(train_data.class_indices.keys())
num_images_per_class = 3

plt.figure(figsize=(15, 10))
plot_index = 1

for cls in classes:
    class_dir = os.path.join("dataset", "test", cls)
    if not os.path.isdir(class_dir):
        continue
    images = [f for f in os.listdir(class_dir) if f.lower().endswith(('.png','.jpg','.jpeg'))][:num_images_per_class]

    for img_name in images:
        img_path = os.path.join(class_dir, img_name)
        pil_img = image.load_img(img_path, target_size=(128,128))
        img_array = image.img_to_array(pil_img)            # values 0..255
        img_array_proc = preprocessing_function(img_array) # preprocess (0..1)
        img_array_proc = np.expand_dims(img_array_proc, axis=0)

        pred = model.predict(img_array_proc)
        class_index = np.argmax(pred)
        class_label = classes[class_index]

        plt.subplot(len(classes), num_images_per_class, plot_index)
        plt.imshow(pil_img)
        plt.title(class_label)
        plt.axis("off")
        plot_index += 1

plt.tight_layout()
plt.show()
