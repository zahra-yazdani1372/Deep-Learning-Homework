#exercise3

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from tensorflow import keras

# 1. Load the previously trained model
loaded_model = keras.models.model_from_json(
    open(r"G:\Deep-Learning-Practice\file2_model.json").read()
)

loaded_model.load_weights(
    r"G:\Deep-Learning-Practice\file2_model.weights.h5"
)

print("Model loaded successfully!")

# 2. Load my handwritten digit
img = Image.open(r"G:\Deep-Learning-Practice\my_digit.png")
img = img.convert("L")
img_array = np.array(img)

# 3. Invert colors: black digit on white background
if img_array.mean() > 127:
    img_array = 255 - img_array

# 4. Detect digit boundaries
mask = img_array > 30

if not np.any(mask):
    raise ValueError("No digit detected!")

rows = np.where(mask.any(axis=1))[0]
cols = np.where(mask.any(axis=0))[0]

top, bottom = rows[0], rows[-1] + 1
left, right = cols[0], cols[-1] + 1

# 5. Crop and resize
digit = Image.fromarray(img_array).crop(
    (left, top, right, bottom)
)

digit.thumbnail((20, 20))

# 6. Put digit on a 28x28 black background
canvas = Image.new("L", (28, 28), 0)

x = (28 - digit.width) // 2
y = (28 - digit.height) // 2

canvas.paste(digit, (x, y))

# 7. Normalize image
input_image = np.array(canvas).astype("float32") / 255.0
input_image = input_image.reshape(1, 28, 28)

# 8. Predict
prediction = loaded_model.predict(input_image, verbose=0)

predicted_digit = np.argmax(prediction[0])

print("Predicted digit:", predicted_digit)
print("Confidence:", prediction[0][predicted_digit] * 100, "%")

# 9. Display processed image
plt.imshow(input_image[0], cmap="gray")
plt.title(f"Predicted digit: {predicted_digit}")
plt.axis("off")
plt.show()

# 10. Show probabilities
for i, probability in enumerate(prediction[0]):
    print(f"Digit {i}: {probability * 100:.2f}%")
