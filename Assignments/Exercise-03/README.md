# Exercise 03 – Handwritten Digit Recognition Using MNIST

## تمرین سوم – تشخیص اعداد دست‌نویس با استفاده از MNIST

## 1. Introduction | مقدمه

The objective of this exercise is to use a previously trained neural network to recognize handwritten digits from input images.

In this project, a Multi-Layer Perceptron (MLP) trained on the MNIST dataset is loaded and used to classify handwritten digits into ten classes (0–9).

هدف این تمرین استفاده از یک شبکه عصبی آموزش‌دیده برای تشخیص اعداد دست‌نویس است. مدل آموزش‌دیده در تمرین دوم بارگذاری می‌شود و برای پیش‌بینی اعداد جدید مورد استفاده قرار می‌گیرد.

## 2. Project Objectives | اهداف تمرین

- Load a previously trained MNIST model.
- Evaluate the model on the MNIST test dataset.
- Calculate test accuracy and test loss.
- Read a handwritten digit image from the computer.
- Preprocess the input image to match the MNIST format.
- Predict the handwritten digit.
- Display prediction probabilities for all ten classes (0–9).
- Save prediction results as CSV and PNG files.

## 3. Project Structure | ساختار پروژه

```text
Exercise-03/
│
├── README.md
├── file1.py
├── file2.py
├── file2_model.json
├── file2_model.weights.h5
├── exercise3.py
├── mnist.npz
├── my_digit.png
│
└── results/
    ├── prediction_results.csv
    └── prediction_visualization.png
```

## 4. Model Architecture | معماری مدل

The trained model uses the following architecture:

| Layer | Configuration |
|---|---|
| Input | 28 × 28 pixels |
| Flatten | Converts image into a 1D vector |
| Dense | 512 neurons, ReLU |
| Output | 10 neurons, Softmax |

**Training configuration:**

- Optimizer: Adam
- Loss function: Categorical Crossentropy
- Batch size: 100
- Epochs: 10

The model was trained in Exercise 02 and saved as a JSON architecture file and an H5 weights file.

## 5. Image Preprocessing | پیش‌پردازش تصویر

The input handwritten image is processed before prediction:

1. Convert the image to grayscale.
2. Invert colors when necessary.
3. Remove background noise.
4. Crop the digit.
5. Resize it while preserving its aspect ratio.
6. Place the digit in the center of a 28 × 28 image.
7. Normalize pixel values to the range [0, 1].

## 6. Model Evaluation | ارزیابی مدل

The trained model was evaluated using the MNIST test dataset.

**Actual evaluation results:**

| Metric | Result |
|---|---:|
| Test samples | 10,000 |
| Correct predictions | 9,779 |
| Incorrect predictions | 221 |
| Test Accuracy | **97.79%** |
| Test Loss | 0.0853 |

The test accuracy was calculated by comparing the predicted classes with the actual labels of all 10,000 test images.

دقت مدل با مقایسه پیش‌بینی شبکه عصبی و برچسب واقعی تمام ۱۰٬۰۰۰ تصویر مجموعه تست محاسبه شده است.

## 7. Handwritten Digit Prediction | پیش‌بینی عدد دست‌نویس

The trained model was tested using the custom handwritten image `my_digit.png`.

**Prediction result:**

| Digit | Probability |
|---|---:|
| 0 | 0.00% |
| 1 | 0.00% |
| 2 | 11.66% |
| 3 | 0.73% |
| 4 | 0.01% |
| 5 | 0.00% |
| 6 | 0.00% |
| 7 | 0.11% |
| 8 | 35.34% |
| 9 | 52.15% |

**Predicted digit: 9**

**Confidence: 52.15%**

The model assigned the highest output probability to digit 9.

## 8. Results and Visualization | نتایج و نمودار

The program automatically generates two output files:

- `prediction_results.csv`: Contains the probability of each digit and its ranking.
- `prediction_visualization.png`: Displays the processed handwritten image and the probability distribution across all ten classes.

## 9. How to Run | نحوه اجرا

Install the required packages:

```bash
pip install tensorflow numpy pandas matplotlib pillow
```

Run the program:

```bash
python exercise3.py
```

To test another handwritten image:

```bash
python exercise3.py path/to/your_image.png
```

## 10. Conclusion | نتیجه‌گیری

In this exercise, a previously trained neural network was successfully loaded and used for handwritten digit recognition.

The model achieved **97.79% accuracy** on the MNIST test dataset.

It was also able to process a custom handwritten image and provide prediction probabilities for all ten digit classes.

This exercise demonstrates the complete process of loading a trained model, evaluating its performance, preprocessing a new image, and performing digit classification.
