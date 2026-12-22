
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from tensorflow import keras


# ============================================================
# 1. File paths and settings
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_JSON = BASE_DIR / "file2_model.json"
MODEL_WEIGHTS = BASE_DIR / "file2_model.weights.h5"
MNIST_DATA = BASE_DIR / "mnist.npz"

DEFAULT_IMAGE = BASE_DIR / "my_digit.png"

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# ============================================================
# 2. Load the trained model
# ============================================================

print("\nLoading trained model...")

with open(MODEL_JSON, "r") as json_file:
    model = keras.models.model_from_json(json_file.read())

model.load_weights(MODEL_WEIGHTS)

print("Model loaded successfully!")


# ============================================================
# 3. Evaluate model accuracy on MNIST test dataset
# ============================================================

print("\n" + "=" * 55)
print("MODEL EVALUATION ON MNIST TEST DATASET")
print("=" * 55)

with np.load(MNIST_DATA) as data:
    x_test = data["x_test"].astype("float32")
    y_test = data["y_test"]

# Normalize pixel values
x_test = x_test / 255.0

# Predict all test images
y_pred = model.predict(
    x_test,
    batch_size=256,
    verbose=0
)

# Get predicted digit for each test image
predicted_classes = np.argmax(y_pred, axis=1)

# Calculate accuracy manually
correct_predictions = np.sum(predicted_classes == y_test)
total_samples = len(y_test)
incorrect_predictions = total_samples - correct_predictions

test_accuracy = (
    correct_predictions / total_samples
) * 100

# Calculate categorical cross-entropy loss
y_test_categorical = keras.utils.to_categorical(
    y_test,
    num_classes=10
)

loss_values = keras.losses.categorical_crossentropy(
    y_test_categorical,
    y_pred
)

test_loss = np.mean(
    loss_values.numpy()
    if hasattr(loss_values, "numpy")
    else loss_values
)

print(f"Total test images:       {total_samples}")
print(f"Correct predictions:    {correct_predictions}")
print(f"Incorrect predictions:  {incorrect_predictions}")
print(f"Test Loss:               {test_loss:.4f}")
print(f"Test Accuracy:           {test_accuracy:.2f}%")


# ============================================================
# 4. Preprocess a handwritten digit image
# ============================================================

def preprocess_image(image_path):

    image = Image.open(image_path).convert("L")

    image_array = np.array(image)

    # Convert dark digits on a light background
    # into white digits on a black background.
    if np.mean(image_array) > 127:
        image_array = 255 - image_array

    # Remove very small background noise
    image_array[image_array < 30] = 0

    # Find the digit boundaries
    coordinates = np.argwhere(image_array > 30)

    if len(coordinates) == 0:
        raise ValueError(
            "No handwritten digit detected in the image."
        )

    y_min, x_min = coordinates.min(axis=0)
    y_max, x_max = coordinates.max(axis=0)

    cropped = image_array[
        y_min:y_max + 1,
        x_min:x_max + 1
    ]

    # Resize while preserving aspect ratio
    height, width = cropped.shape

    scale = 20.0 / max(height, width)

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    resized = Image.fromarray(cropped).resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    resized_array = np.array(resized)

    # Place the digit in the center of a 28x28 image
    final_image = np.zeros((28, 28), dtype=np.uint8)

    x_offset = (28 - new_width) // 2
    y_offset = (28 - new_height) // 2

    final_image[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized_array

    # Normalize pixel values
    final_image = final_image.astype("float32") / 255.0

    # Add batch dimension: (1, 28, 28)
    final_image = np.expand_dims(final_image, axis=0)

    return final_image


# ============================================================
# 5. Predict a handwritten digit
# ============================================================

def predict_handwritten_digit(image_path):

    print("\n" + "=" * 55)
    print("HANDWRITTEN DIGIT RECOGNITION")
    print("=" * 55)

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    processed_image = preprocess_image(image_path)

    # Predict probabilities
    probabilities = model.predict(
        processed_image,
        verbose=0
    )[0]

    predicted_digit = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_digit]) * 100

    print(f"\nInput image: {image_path.name}")
    print(f"Predicted digit: {predicted_digit}")
    print(f"Confidence: {confidence:.2f}%")

    print("\nProbability of each digit:")

    for digit in range(10):
        probability = probabilities[digit] * 100

        print(
            f"Digit {digit}: {probability:7.2f}%"
        )

    print(
        f"\nTotal probability: "
        f"{np.sum(probabilities) * 100:.2f}%"
    )

    # ========================================================
    # 6. Save prediction results as CSV
    # ========================================================

    results_df = pd.DataFrame({
        "Digit": np.arange(10),
        "Probability": probabilities * 100
    })

    results_df["Rank"] = (
        results_df["Probability"]
        .rank(ascending=False, method="min")
        .astype(int)
    )

    results_df = results_df.sort_values(
        by="Probability",
        ascending=False
    )

    csv_path = RESULTS_DIR / "prediction_results.csv"

    results_df.to_csv(
        csv_path,
        index=False,
        float_format="%.4f"
    )

    print(f"\nCSV results saved to: {csv_path}")

    # ========================================================
    # 7. Create and save visualization
    # ========================================================

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5)
    )

    # Display processed input image
    axes[0].imshow(
        processed_image[0],
        cmap="gray"
    )

    axes[0].set_title(
        f"Input Image\nPredicted: {predicted_digit}"
    )

    axes[0].axis("off")

    # Display probabilities
    axes[1].bar(
        np.arange(10),
        probabilities * 100
    )

    axes[1].set_xticks(np.arange(10))
    axes[1].set_xlabel("Digit")
    axes[1].set_ylabel("Probability (%)")

    axes[1].set_title(
        "Prediction Probability for Each Digit"
    )

    axes[1].set_ylim(0, 100)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()

    image_output_path = (
        RESULTS_DIR / "prediction_visualization.png"
    )

    plt.savefig(
        image_output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print(
        f"Visualization saved to: {image_output_path}"
    )

    print("\nPrediction completed successfully!")


# ============================================================
# 8. Main program
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="MNIST handwritten digit recognition"
    )

    parser.add_argument(
        "image",
        nargs="?",
        default=str(DEFAULT_IMAGE),
        help="Path to handwritten digit image"
    )

    args = parser.parse_args()

    predict_handwritten_digit(args.image)
