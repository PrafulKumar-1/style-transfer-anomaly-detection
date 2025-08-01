import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from PIL import Image
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim

# Function to load an image
def load_image(image_path, max_dim=512):
    img = tf.io.read_file(image_path)
    img = tf.image.decode_image(img, channels=3, dtype=tf.float32)

    shape = tf.cast(tf.shape(img)[:-1], tf.float32)
    long_dim = max(shape)
    scale = max_dim / long_dim

    new_shape = tf.cast(shape * scale, tf.int32)

    img = tf.image.resize(img, new_shape)
    img = img[tf.newaxis, :]
    return img

# Function to convert a tensor to an image
def tensor_to_image(tensor):
    tensor = tensor*255
    tensor = np.array(tensor, dtype=np.uint8)
    if np.ndim(tensor)>3:
        assert tensor.shape[0] == 1
        tensor = tensor[0]
    return Image.fromarray(tensor)

# Function to perform style transfer
def style_transfer(content_image, style_image, hub_module):
    style_predict_path = tf.keras.utils.get_file('style_predict.tflite',
                                                 'https://tfhub.dev/google/lite-model/arbitrary-image-stylization-v1-256/int8/prediction/1?lite-format=tflite')
    style_transform_path = tf.keras.utils.get_file('style_transform.tflite',
                                                   'https://tfhub.dev/google/lite-model/arbitrary-image-stylization-v1-256/int8/transfer/1?lite-format=tflite')
    style_predict_model = tf.lite.Interpreter(model_path=style_predict_path)
    style_predict_model.allocate_tensors()
    style_transform_model = tf.lite.Interpreter(model_path=style_transform_path)
    style_transform_model.allocate_tensors()

    def run_style_predict(preprocessed_style_image):
        style_predict_model.tensor(style_predict_model.get_input_details()[0]['index']).write(preprocessed_style_image)
        style_predict_model.invoke()
        style_features = style_predict_model.tensor(style_predict_model.get_output_details()[0]['index']).numpy()
        return style_features

    def run_style_transform(style_features, preprocessed_content_image):
        style_transform_model.tensor(style_transform_model.get_input_details()[0]['index']).write(preprocessed_content_image)
        style_transform_model.tensor(style_transform_model.get_input_details()[1]['index']).write(style_features)
        style_transform_model.invoke()
        stylized_image = style_transform_model.tensor(style_transform_model.get_output_details()[0]['index']).numpy()
        return stylized_image

    style_features = run_style_predict(style_image)
    stylized_image = run_style_transform(style_features, content_image)
    return stylized_image

# Function to detect anomalies using structural similarity index (SSIM)
def detect_anomalies(original_image, stylized_image):
    original_gray = tf.image.rgb_to_grayscale(original_image)[0, :, :, 0].numpy()
    stylized_gray = tf.image.rgb_to_grayscale(stylized_image)[0, :, :, 0].numpy()

    (score, diff) = ssim(original_gray, stylized_gray, full=True)
    diff = (diff * 255).astype("uint8")
    return score, diff

# Synthetic data: Create dummy images
content_image = np.random.rand(1, 256, 256, 3).astype(np.float32)
style_image = np.random.rand(1, 256, 256, 3).astype(np.float32)

# Load style transfer model
hub_module = hub.load('https://tfhub.dev/google/magenta/arbitrary-image-stylization-v1-256/2')

# Perform style transfer
stylized_image = style_transfer(content_image, style_image, hub_module)

# Detect anomalies
score, diff = detect_anomalies(content_image, stylized_image)

# Print SSIM score
print("SSIM: {}".format(score))

# Visualize results (optional)
plt.figure(figsize=(12, 6))
plt.subplot(1, 3, 1)
plt.imshow(tensor_to_image(content_image))
plt.title('Original Image')

plt.subplot(1, 3, 2)
plt.imshow(tensor_to_image(stylized_image))
plt.title('Stylized Image')

plt.subplot(1, 3, 3)
plt.imshow(diff, cmap='gray')
plt.title('Difference (Anomaly Map)')

plt.show()