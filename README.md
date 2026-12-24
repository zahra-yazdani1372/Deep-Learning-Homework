# Deep Learning Homework

**Author:** Zahra Yazdani  
**Course:** Deep Learning  
**GitHub Repository:** [Deep-Learning-Homework](https://github.com/zahra-yazdani1372/Deep-Learning-Homework)

---

## فارسی | معرفی پروژه

این مخزن شامل تمرین‌ها، پیاده‌سازی‌های عملی، آزمایش‌ها و مطالب آموزشی درس یادگیری عمیق (Deep Learning) است.

هدف این پروژه، درک مفاهیم اصلی یادگیری عمیق از طریق مطالعه مبانی نظری، پیاده‌سازی شبکه‌های عصبی، انجام آزمایش‌های عملی و تحلیل نتایج است.

ساختار مخزن به دو بخش اصلی تقسیم شده است:

- **Professor-Materials:** فایل‌ها، کدها و نوت‌بوک‌های اولیه ارائه‌شده توسط استاد.
- **Assignments:** پاسخ‌ها، کدنویسی‌ها، توضیحات نظری، آزمایش‌ها و نتایج پیاده‌سازی‌شده توسط من.

فایل‌های اصلی استاد بدون تغییر در پوشه مربوطه نگهداری می‌شوند و پاسخ هر تمرین در پوشه اختصاصی خودش قرار می‌گیرد.

## English | Project Overview

This repository contains homework assignments, practical implementations, experiments, and learning materials for the Deep Learning course.

The main objective is to understand fundamental deep learning concepts through theoretical study, neural network implementation, practical experiments, and result analysis.

The repository is divided into two main sections:

- **Professor-Materials:** Original files, code, and notebooks provided by the professor.
- **Assignments:** My own solutions, implementations, theoretical explanations, experiments, and results.

The original course materials are kept separate from my personal work. Each assignment has its own directory for its solution and related resources.

---

# Repository Structure | ساختار مخزن

```text
Deep-Learning-Homework/
│
├── README.md
├── requirements.txt
│
├── Professor-Materials/
│   │
│   ├── MNIST/
│   │   ├── 1-MNIST_Visualize.ipynb
│   │   ├── 2-MNIST_MLP.ipynb
│   │   └── 3-MNIST_Questions.ipynb
│   │
│   └── sequence_to_sequence_addition.ipynb
│
└── Assignments/
    │
    ├── Exercise-01/
    │   ├── README.md
    │   ├── solution.ipynb
    │   └── figures/
    │
    ├── Exercise-02/
    │   ├── README.md
    │   └── solution.ipynb
    │
    ├── Exercise-03/
    │   ├── README.md
    │   ├── solution.ipynb
    │   └── results/
    │
    ├── Exercise-04/
    │   ├── README.md
    │   ├── solution.ipynb
    │   └── figures/
    │
    ├── Exercise-05/
    │   ├── README.md
    │   ├── solution.ipynb
    │   └── results/
    │
    └── Exercise-06/
        ├── README.md
        ├── solution.ipynb
        └── results/
```

*Note: Additional files, scripts, figures, and result directories may be added as the assignments develop.*

---

# Homework Assignments | تمرین‌های درس

## Exercise 01 — Multi-Layer Perceptron (MLP)
### محاسبه تعداد پارامترها در شبکه پرسپترون چندلایه

**Question (English):**

Explain how to calculate the number of parameters in a Multi-Layer Perceptron (MLP) neural network.

Use 10 review articles published within the last three years to support your explanation. Include appropriate citations, figures from the selected articles, and relevant references.

**صورت سؤال (فارسی):**

نحوه محاسبه پارامترها در شبکه پرسپترون چندلایه (MLP) را توضیح دهید.

برای پاسخ به این تمرین، ۱۰ مقاله مروری منتشرشده در سه سال گذشته را در این زمینه بررسی کنید و با استناد به آن‌ها، همراه با شکل‌های مرتبط از مقالات و فهرست منابع، پاسخ خود را ارائه دهید.

**Main topics | موضوعات اصلی:**

- Understanding the architecture of an MLP.
- Calculating weights and biases.
- Calculating the total number of parameters in different network architectures.
- Understanding trainable and non-trainable parameters.
- Studying other relevant model parameters and configuration settings.
- Analyzing how the number of layers and neurons affects model complexity.

**Solution directory:** `Assignments/Exercise-01/`

---

## Exercise 02 — Loss Functions and Optimizers
### توابع هزینه و الگوریتم‌های بهینه‌سازی

**Question (English):**

Introduce five different optimization algorithms (optimizers) and five different loss functions. Explain their mathematical formulas and provide descriptions of how they work.

**صورت سؤال (فارسی):**

۵ مورد از الگوریتم‌های بهینه‌سازی (Optimizer) و ۵ مورد از توابع هزینه (Loss Function) را همراه با فرمول ریاضی و توضیحات مربوط به هرکدام معرفی کنید.

**Main topics | موضوعات اصلی:**

- Introducing five optimization algorithms.
- Introducing five loss functions.
- Explaining the mathematical formulas of each method.
- Describing their working principles.
- Comparing their applications, advantages, and limitations.

**Solution directory:** `Assignments/Exercise-02/`

---

## Exercise 03 — MNIST Handwritten Digit Classification
### طبقه‌بندی ارقام دست‌نویس با استفاده از مجموعه داده MNIST

**Question (English):**

Based on the MNIST codes shared in the class group, provide a handwritten digit to the trained model and make the model recognize which digit it is.

The three code files shared in the group should be used as the reference for this exercise.

**صورت سؤال (فارسی):**

طبق کدهای مربوط به مجموعه داده MNIST که در گروه ارسال شده‌اند، یک عدد دست‌نویس به مدلی که آموزش داده‌اید بدهید و از مدل بخواهید تشخیص دهد چه عددی است.

(سه کد مربوط به MNIST در گروه قرار داده شده‌اند.)

**Main topics | موضوعات اصلی:**

- Understanding the MNIST dataset.
- Visualizing handwritten digit images.
- Building and training an MLP classifier.
- Preparing a handwritten digit image as model input.
- Using the trained model to predict a new handwritten digit.
- Displaying the predicted digit and its confidence.
- Evaluating the model's performance.

**Professor's materials | فایل‌های استاد:**

- `Professor-Materials/MNIST/1-MNIST_Visualize.ipynb`
- `Professor-Materials/MNIST/2-MNIST_MLP.ipynb`
- `Professor-Materials/MNIST/3-MNIST_Questions.ipynb`

**Solution directory:** `Assignments/Exercise-03/`

---

## Exercise 04 — Gradient Descent (GD) vs. Stochastic Gradient Descent (SGD)
### مقایسه گرادیان کاهشی و گرادیان کاهشی تصادفی

**Question (English):**

When do we use Stochastic Gradient Descent (SGD), and what is the difference between SGD and Gradient Descent (GD)?

**صورت سؤال (فارسی):**

ما چه زمانی از استوکستیک گرادیان دیسنت (Stochastic Gradient Descent) استفاده می‌کنیم و تفاوت آن با گرادیان دیسنت (Gradient Descent) چیست؟

**Main topics | موضوعات اصلی:**

- Understanding Gradient Descent.
- Understanding Stochastic Gradient Descent.
- Explaining their mathematical formulations and update rules.
- Comparing their advantages and disadvantages.
- Discussing computational cost and convergence behavior.
- Explaining when each method is appropriate.

**Solution directory:** `Assignments/Exercise-04/`

---

## Exercise 05 — Character-Level Arithmetic Using MLP
### جمع و تفریق سه‌رقمی با استفاده از MLP و ورودی کاراکتری

**Question (English):**

Implement three-digit addition and subtraction by treating numbers as sequences of characters rather than numerical values.

The input consists of 7 characters, and the output consists of 4 characters. The first output character may be a negative sign.

Train an MLP model using the sequence-to-sequence approach, following the example shared in the class group.

**صورت سؤال (فارسی):**

محاسبه جمع و تفریق سه‌رقمی را انجام دهید؛ اما به اعداد به‌صورت عددی نگاه نکنید، بلکه آن‌ها را به شکل کاراکتری در نظر بگیرید.

یعنی ۷ کاراکتر ورودی و ۴ کاراکتر خروجی داشته باشیم. کاراکتر اول خروجی ممکن است علامت منفی باشد.

با استفاده از شبکه MLP و روش Sequence-to-Sequence، مدلی آموزش دهید که بتواند این عملیات را یاد بگیرد. نمونه کد مربوط به این تمرین در گروه قرار داده شده است.

**Main topics | موضوعات اصلی:**

- Character-level representation of numbers.
- Preparing input sequences with 7 characters.
- Preparing output sequences with 4 characters.
- Handling negative results.
- Building an MLP-based sequence learning model.
- Generating training and testing datasets.
- Training and evaluating the model.
- Testing the model with new arithmetic expressions.

**Professor's material | فایل استاد:**

- `Professor-Materials/sequence_to_sequence_addition.ipynb`

**Solution directory:** `Assignments/Exercise-05/`

---

## Exercise 06 — CNN, RNN, and GRU for Arithmetic Operations
### پیاده‌سازی CNN، RNN و GRU برای عملیات ریاضی

**Question (English):**

Implement CNN, RNN, and GRU architectures for the previous exercise. Additionally, consider multiplication and division operations for your own implementation, excluding addition and subtraction.

**صورت سؤال (فارسی):**

برای تمرین قبل، شبکه‌های CNN، RNN و GRU را پیاده‌سازی کنید. همچنین برای پیاده‌سازی خودتان عملیات ضرب و تقسیم را نیز در نظر بگیرید (به‌جز جمع و تفریق).

**Main topics | موضوعات اصلی:**

- Implementing a CNN model.
- Implementing an RNN model.
- Implementing a GRU model.
- Applying these architectures to arithmetic learning tasks.
- Implementing multiplication and division.
- Preparing suitable datasets for each operation.
- Training and evaluating the models.
- Comparing the performance of CNN, RNN, and GRU.

**Solution directory:** `Assignments/Exercise-06/`

---

# Professor-Provided Materials | فایل‌های ارائه‌شده توسط استاد

The `Professor-Materials/` directory contains the original notebooks and learning materials provided by the professor.

این پوشه شامل فایل‌ها و نوت‌بوک‌های اصلی ارائه‌شده توسط استاد است. این فایل‌ها به‌صورت جداگانه نگهداری می‌شوند تا از پاسخ‌ها و تغییرات شخصی من تفکیک باشند.

| File | Description |
|---|---|
| `1-MNIST_Visualize.ipynb` | Visualization of the MNIST dataset |
| `2-MNIST_MLP.ipynb` | MLP implementation using MNIST |
| `3-MNIST_Questions.ipynb` | MNIST exercises and questions |
| `sequence_to_sequence_addition.ipynb` | Sequence-to-sequence addition example |

---

# My Solutions | پاسخ‌ها و پیاده‌سازی‌های من

All personal solutions and implementations are stored in the `Assignments/` directory.

تمام پاسخ‌ها، کدها، آزمایش‌ها و نتایج مربوط به کارهای شخصی من در پوشه `Assignments/` قرار می‌گیرند.

Each exercise directory may contain:

- `README.md`: Problem description, theoretical explanations, mathematical formulas, references, and solution details.
- `solution.ipynb`: Python implementation, experiments, and analysis.
- `figures/`: Diagrams, plots, and relevant research figures.
- `results/`: Model outputs, evaluation results, and generated files.

ساختار هر تمرین با توجه به نیاز آن می‌تواند شامل فایل توضیحات، کدهای اجرایی، شکل‌ها و نتایج آزمایش‌ها باشد.

---

# Technologies and Libraries | ابزارها و کتابخانه‌ها

The following technologies and libraries may be used throughout the assignments:

| Technology / Library | Purpose |
|---|---|
| Python | Programming language |
| NumPy | Numerical computations |
| Pandas | Data manipulation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning utilities |
| TensorFlow / Keras | Deep learning implementation |
| PyTorch | Deep learning implementation |
| Jupyter Notebook | Interactive coding and experiments |

---

# Installation and Usage | نصب و اجرا

### 1. Clone the repository

```bash
git clone https://github.com/zahra-yazdani1372/Deep-Learning-Homework.git
```

### 2. Navigate to the project directory

```bash
cd Deep-Learning-Homework
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Open the notebooks

Open the notebooks using Jupyter Notebook, JupyterLab, or Google Colab.

---

# Assignment Progress | وضعیت تمرین‌ها

The progress of each assignment will be updated as the work is completed.

وضعیت هر تمرین با پیشرفت و تکمیل آن به‌روزرسانی خواهد شد.

| Exercise | Topic | Status |
|---|---|---|
| 01 | MLP Parameter Calculation | In Progress |
| 02 | Loss Functions and Optimizers | Pending |
| 03 | MNIST Handwritten Digit Classification | In Progress |
| 04 | Gradient Descent vs. SGD | In Progress |
| 05 | Character-Level Arithmetic Using MLP | In Progress |
| 06 | CNN, RNN, and GRU | Pending |

---

# Author | نویسنده

**Zahra Yazdani**

Deep Learning Course

GitHub: [zahra-yazdani1372](https://github.com/zahra-yazdani1372)

Repository: [Deep-Learning-Homework](https://github.com/zahra-yazdani1372/Deep-Learning-Homework)

This repository is maintained for educational purposes as part of the Deep Learning course.

این مخزن با هدف یادگیری، تمرین و پیاده‌سازی مفاهیم درس یادگیری عمیق تهیه و نگهداری می‌شود.
