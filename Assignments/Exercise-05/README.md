# Exercise 05 — Character-Level Arithmetic Using MLP
# تمرین پنجم — انجام عملیات جمع و تفریق در سطح کاراکتر با MLP

## 1. Problem Description | شرح مسئله

**English**

The objective of this assignment is to train a Multi-Layer Perceptron (MLP) to perform three-digit addition and subtraction using character-level input and output representations.

Instead of treating numbers as numerical values, each arithmetic expression is represented as a sequence of characters.

**فارسی**

هدف این تمرین، آموزش یک شبکه عصبی از نوع MLP برای انجام عملیات جمع و تفریق اعداد سه‌رقمی در سطح کاراکتر است.

در این روش، به‌جای در نظر گرفتن اعداد به‌صورت مقادیر عددی، هر عبارت ریاضی به‌عنوان دنباله‌ای از کاراکترها به شبکه داده می‌شود.

## 2. Input and Output Representation | ساختار ورودی و خروجی

- Input length: 7 characters
- Output length: 4 characters
- Encoding: One-hot encoding
- Operations: Addition (+) and Subtraction (-)

طول ورودی ۷ کاراکتر و طول خروجی ۴ کاراکتر است. عملیات جمع و تفریق به‌صورت دو مسئله مستقل پیاده‌سازی شده‌اند.

**Examples | مثال‌ها**

| Input | Expected Output |
|---|---|
| `125+234` | `0359` |
| `125-234` | `-109` |
| `500-250` | `0250` |
| `999+999` | `1998` |

## 3. Model Architecture | معماری مدل

The MLP architecture consists of:

- Flatten layer
- Dense layer with 256 neurons and ReLU activation
- Dense layer with 256 neurons and ReLU activation
- Output Dense layer
- Reshape layer
- Softmax activation

معماری شبکه شامل لایه‌های Flatten و Dense و در نهایت Reshape و Softmax است.

Two independent models were implemented:

1. Addition MLP
2. Subtraction MLP

دو مدل مستقل برای یادگیری جمع و تفریق آموزش داده شده‌اند.

## 4. Dataset | مجموعه داده

The training and testing samples were generated programmatically using Python and NumPy.

- Training samples: 50,000 per operation
- Testing samples: 5,000 per operation

نمونه‌های آموزشی و آزمایشی به‌صورت برنامه‌نویسی‌شده با استفاده از Python و NumPy تولید شده‌اند.

## 5. Evaluation | ارزیابی

The models were evaluated using:

- Character Accuracy
- Exact Match Accuracy

معیار Character Accuracy میزان صحت پیش‌بینی کاراکترها را نشان می‌دهد؛ درحالی‌که Exact Match Accuracy فقط زمانی پاسخ را صحیح در نظر می‌گیرد که تمام کاراکترهای خروجی درست باشند.

## 6. Experimental Results | نتایج آزمایش

| Operation | Character Accuracy | Exact Match Accuracy |
|---|---:|---:|
| Addition | 100% | 100% |
| Subtraction | 99.97% | 99.88% |

نتایج نشان می‌دهند که هر دو مدل توانسته‌اند عملیات موردنظر را با دقت بالایی یاد بگیرند.

## 7. Project Files | فایل‌های پروژه

- `Exercise_05_MLP.py`: Main implementation / کد اصلی
- `models/`: Trained models / مدل‌های آموزش‌دیده
- `results/`: Evaluation results / نتایج ارزیابی
- `figures/`: Visualizations / نمودارها و تصاویر

## 8. Technologies | فناوری‌های استفاده‌شده

Python, NumPy, TensorFlow, Keras, Matplotlib

## 9. Conclusion | نتیجه‌گیری

This assignment demonstrates how an MLP can learn arithmetic operations using character-level representations rather than conventional numerical input.

این تمرین نشان می‌دهد که یک شبکه MLP می‌تواند عملیات حسابی را با استفاده از نمایش کاراکتری ورودی و خروجی یاد بگیرد.

---
**Course:** Deep Learning  
**Assignment:** Exercise 05  
**Author:** Zahra Yazdani
