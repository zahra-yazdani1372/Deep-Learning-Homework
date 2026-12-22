# Exercise 03 – Handwritten Digit Recognition Using MNIST
# تمرین سوم – تشخیص اعداد دست‌نویس با استفاده از MNIST

---

## 🇬🇧 English

### 1. Introduction

The objective of this exercise is to use a previously trained Multi-Layer Perceptron (MLP) model to recognize handwritten digits from user-provided images.

The model is trained using the MNIST dataset, which contains grayscale images of handwritten digits (0–9), each with a resolution of 28 × 28 pixels.

Instead of training a new model, this exercise loads the architecture and trained weights saved in Exercise 02 and uses them to classify a handwritten digit.

### 2. Project Structure and File Descriptions

| File | Description |
|---|---|
| `exercise3.py` | Main script for loading the trained model, preprocessing a handwritten image, and predicting its digit. |
| `file1.py` | Initial exploration and visualization of the MNIST dataset, including image samples and digit distribution. |
| `file2.py` | Model development and training. It explores different output configurations, activation functions, and loss functions before saving the final model. |
| `file2_model.json` | Stores the architecture of the trained neural network. |
| `file2_model.weights.h5` | Stores the trained weights of the final neural network. |
| `mnist.npz` | Contains the MNIST training and testing datasets. |
| `my_digit.png` | A handwritten digit image provided as input to the trained model. |

### 3. Model Architecture

The final model used in this exercise is a Multi-Layer Perceptron (MLP) with the following architecture:

- Input layer: 28 × 28 grayscale image
- Flatten layer: Converts the image into a one-dimensional vector.
- Hidden layer: 512 neurons with ReLU activation.
- Output layer: 10 neurons with Softmax activation.
- Optimizer: Adam
- Loss function: Categorical Crossentropy
- Number of epochs: 10
- Batch size: 100

### 4. Image Preprocessing

Before classification, the handwritten image goes through several preprocessing steps:

1. Loading the image.
2. Converting it to grayscale.
3. Inverting image colors when necessary.
4. Detecting the digit boundaries.
5. Cropping the digit.
6. Resizing it while maintaining its aspect ratio.
7. Centering it on a 28 × 28 black background.
8. Normalizing pixel values to the range [0, 1].

These steps help make the handwritten image compatible with the MNIST model input format.

### 5. Prediction and Results

The trained model predicts the digit from the processed handwritten image.

The script displays:

- The predicted digit.
- The model's confidence score.
- The probability assigned to each digit from 0 to 9.
- A visualization of the processed input image.

**Prediction summary:**

| Evaluation item | Result |
|---|---|
| Input image | `my_digit.png` |
| Actual digit (True Label) | To be specified |
| Predicted digit | Generated when the script runs |
| Confidence | Generated when the script runs |

The actual digit should be specified based on the number written in the input image. The predicted digit and confidence are obtained directly from the trained model.

### 6. How to Run

Install the required libraries:

```bash
pip install tensorflow numpy matplotlib pillow
```

Make sure the following files are available in the working directory:

- `exercise3.py`
- `file2_model.json`
- `file2_model.weights.h5`
- `my_digit.png`

Update the file paths in `exercise3.py` if necessary, then execute:

```bash
python exercise3.py
```

### 7. Conclusion

This exercise demonstrates how a previously trained neural network can be reused for handwritten digit recognition.

It also illustrates the importance of image preprocessing, model serialization, loading trained weights, and interpreting classification probabilities.

---

## 🇮🇷 توضیحات فارسی

### ۱. مقدمه

هدف از این تمرین، استفاده از یک شبکه عصبی پرسپترون چندلایه (MLP) آموزش‌دیده برای تشخیص اعداد دست‌نویس است.

در این تمرین از مجموعه داده MNIST استفاده شده است. این دیتاست شامل تصاویر خاکستری اعداد دست‌نویس از صفر تا ۹ با ابعاد ۲۸ در ۲۸ پیکسل است.

به‌جای آموزش مجدد یک مدل، معماری و وزن‌های مدل آموزش‌دیده در تمرین دوم بارگذاری می‌شوند و برای تشخیص عدد دست‌نویس مورد استفاده قرار می‌گیرند.

### ۲. معرفی فایل‌های پروژه

| نام فایل | توضیحات |
|---|---|
| `exercise3.py` | کد اصلی تمرین سوم؛ مدل آموزش‌دیده را بارگذاری می‌کند، تصویر دست‌نویس را پیش‌پردازش می‌کند و عدد آن را تشخیص می‌دهد. |
| `file1.py` | بررسی اولیه دیتاست MNIST، نمایش نمونه تصاویر و بررسی توزیع تعداد اعداد در مجموعه آموزش و آزمون. |
| `file2.py` | کد آموزش مدل شبکه عصبی و بررسی پیکربندی‌های مختلف لایه خروجی، توابع فعال‌سازی و توابع خطا؛ در نهایت مدل نهایی را ذخیره می‌کند. |
| `file2_model.json` | معماری شبکه عصبی آموزش‌دیده را ذخیره می‌کند. |
| `file2_model.weights.h5` | وزن‌های آموزش‌دیده شبکه عصبی نهایی را نگهداری می‌کند. |
| `mnist.npz` | شامل داده‌های آموزش و آزمون مجموعه داده MNIST است. |
| `my_digit.png` | تصویر عدد دست‌نویسی که به‌عنوان ورودی به مدل داده می‌شود. |

### ۳. معماری مدل

مدل نهایی مورد استفاده در این تمرین از نوع پرسپترون چندلایه (MLP) است و ساختار زیر را دارد:

- لایه ورودی: تصویر خاکستری با ابعاد ۲۸ × ۲۸
- لایه Flatten: تبدیل ماتریس تصویر به بردار یک‌بعدی
- لایه مخفی: شامل ۵۱۲ نورون با تابع فعال‌سازی ReLU
- لایه خروجی: شامل ۱۰ نورون با تابع فعال‌سازی Softmax
- بهینه‌ساز: Adam
- تابع خطا: Categorical Crossentropy
- تعداد دوره‌های آموزش: ۱۰
- اندازه هر دسته: ۱۰۰

### ۴. مراحل پیش‌پردازش تصویر

قبل از اینکه تصویر به شبکه عصبی داده شود، مراحل زیر روی آن انجام می‌شود:

۱. بارگذاری تصویر دست‌نویس

۲. تبدیل تصویر به حالت خاکستری

۳. معکوس کردن رنگ‌ها در صورت نیاز

۴. تشخیص محدوده عدد در تصویر

۵. برش قسمت مربوط به عدد

۶. تغییر اندازه تصویر با حفظ نسبت ابعاد

۷. قرار دادن عدد در مرکز یک تصویر سیاه با ابعاد ۲۸ × ۲۸

۸. نرمال‌سازی مقادیر پیکسل‌ها در بازه صفر تا یک

این مراحل باعث می‌شوند تصویر دست‌نویس از نظر ساختار و فرمت ورودی با تصاویر مجموعه MNIST سازگار شود.

### ۵. پیش‌بینی و نمایش نتایج

پس از پیش‌پردازش تصویر، مدل آموزش‌دیده آن را دریافت کرده و عدد موردنظر را پیش‌بینی می‌کند.

خروجی برنامه شامل موارد زیر است:

- عدد پیش‌بینی‌شده توسط مدل
- میزان اطمینان مدل نسبت به پیش‌بینی
- احتمال تعلق تصویر به هر یک از اعداد صفر تا ۹
- نمایش تصویر پردازش‌شده

**جدول نتایج پیش‌بینی:**

| مورد ارزیابی | نتیجه |
|---|---|
| تصویر ورودی | `my_digit.png` |
| عدد واقعی (True Label) | باید مشخص شود |
| عدد پیش‌بینی‌شده (Predicted Label) | پس از اجرای برنامه |
| میزان اطمینان (Confidence) | پس از اجرای برنامه |

عدد واقعی باید بر اساس عددی که واقعاً در تصویر دست‌نویس شده است مشخص شود. دو مقدار پیش‌بینی و اطمینان نیز مستقیماً از خروجی مدل استخراج می‌شوند.

### ۶. نحوه اجرای برنامه

ابتدا کتابخانه‌های موردنیاز را نصب کنید:

```bash
pip install tensorflow numpy matplotlib pillow
```

اطمینان حاصل کنید فایل‌های زیر در مسیر مناسب قرار دارند:

- `exercise3.py`
- `file2_model.json`
- `file2_model.weights.h5`
- `my_digit.png`

در صورت نیاز مسیر فایل‌ها را در کد اصلاح کنید و سپس برنامه را اجرا کنید:

```bash
python exercise3.py
```

### ۷. نتیجه‌گیری

در این تمرین، نحوه استفاده مجدد از یک شبکه عصبی آموزش‌دیده برای تشخیص اعداد دست‌نویس بررسی شد.

همچنین اهمیت پیش‌پردازش تصاویر، ذخیره‌سازی معماری مدل، بارگذاری وزن‌های آموزش‌دیده و بررسی احتمال‌های خروجی شبکه عصبی مورد بررسی قرار گرفت.

---

**Author:** Zahra Yazdani

**Repository:** [Deep Learning Homework](https://github.com/zahra-yazdani1372/Deep-Learning-Homework)

**Assignment:** Exercise 03 – MNIST Handwritten Digit Recognition
