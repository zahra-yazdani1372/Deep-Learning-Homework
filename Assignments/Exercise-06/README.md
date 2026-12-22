# Exercise 06 — CNN, RNN, and GRU for Arithmetic Operations
# تمرین ششم — پیاده‌سازی عملیات حسابی با CNN، RNN و GRU

## 1. Problem Description | شرح مسئله

### English

The objective of this assignment is to implement and compare three deep learning architectures: Convolutional Neural Networks (CNN), Recurrent Neural Networks (RNN), and Gated Recurrent Units (GRU).

These architectures are applied to arithmetic tasks involving three-digit numbers.

### فارسی

هدف این تمرین، پیاده‌سازی و مقایسه سه معماری یادگیری عمیق CNN، RNN و GRU برای انجام عملیات حسابی روی اعداد سه‌رقمی است.

---

## 2. Experimental Design | طراحی آزمایش

The assignment is divided into two independent parts.

این تمرین به دو بخش مستقل تقسیم شده است.

### Part A — Addition and Subtraction | بخش اول — جمع و تفریق

Three architectures were implemented independently for addition and subtraction:

- CNN Addition
- RNN Addition
- GRU Addition
- CNN Subtraction
- RNN Subtraction
- GRU Subtraction

در این بخش، هر معماری برای عملیات جمع و تفریق به‌صورت مستقل آموزش داده شده است.

### Part B — Multiplication and Division | بخش دوم — ضرب و تقسیم

The same three architectures were applied to multiplication and division:

- CNN Multiplication
- RNN Multiplication
- GRU Multiplication
- CNN Division
- RNN Division
- GRU Division

در این بخش نیز برای هر عملیات سه مدل مستقل آموزش داده شده است.

**Total: 12 independent models | مجموع: ۱۲ مدل مستقل**

---

## 3. Input and Output Representation | نمایش ورودی و خروجی

The input consists of two three-digit numbers and an arithmetic operator.

ورودی شامل دو عدد سه‌رقمی و یک عملگر ریاضی است.

| Operations | Input | Output |
|---|---:|---:|
| Addition and Subtraction | 7 characters | 4 characters |
| Multiplication and Division | 7 characters | 6 characters |

For division, the output contains the three-digit quotient followed by the three-digit remainder.

در عملیات تقسیم، سه کاراکتر اول خروجی نشان‌دهنده خارج‌قسمت و سه کاراکتر بعدی نشان‌دهنده باقی‌مانده هستند.

---

## 4. Model Architectures | معماری مدل‌ها

### CNN — Convolutional Neural Network

A one-dimensional convolutional architecture was implemented using Conv1D layers.

از لایه‌های کانولوشن یک‌بعدی برای استخراج الگوهای موجود در توالی ورودی استفاده شده است.

### RNN — Recurrent Neural Network

A SimpleRNN architecture was used to process sequential character representations.

از شبکه بازگشتی ساده برای پردازش توالی کاراکترها استفاده شده است.

### GRU — Gated Recurrent Unit

A GRU architecture was implemented to model sequential dependencies.

از معماری GRU برای یادگیری وابستگی‌های موجود در توالی ورودی استفاده شده است.

---

## 5. Dataset and Training | داده‌ها و آموزش

For each operation:

| Parameter | Value |
|---|---:|
| Training samples | 30,000 |
| Validation samples | 3,000 |
| Testing samples | 3,000 |
| Maximum epochs | 30 |
| Batch size | 128 |
| Optimizer | Adam |
| Loss function | Categorical Crossentropy |

برای هر عملیات، مجموعه داده آموزشی، اعتبارسنجی و آزمون به‌صورت مستقل تولید شده است.

Early Stopping and ReduceLROnPlateau callbacks were used during training.

در فرایند آموزش از Early Stopping و ReduceLROnPlateau استفاده شده است.

---

## 6. Evaluation Metrics | معیارهای ارزیابی

The following metrics were used:

- Character Accuracy
- Exact Match Accuracy
- Test Loss
- Training Time

علاوه بر ارزیابی معمول، یک آزمون چالشی مستقل با ورودی‌های هدفمند نیز برای بررسی عملکرد مدل‌ها روی نمونه‌های جدید انجام شده است.

---

# 7. Training Curves | نمودارهای روند آموزش

The following figures show the accuracy and loss curves for the CNN, RNN, and GRU models.

نمودارهای زیر روند تغییرات Accuracy و Loss را برای مدل‌های CNN، RNN و GRU در عملیات مختلف نشان می‌دهند.

## 7.1 Addition and Subtraction | جمع و تفریق

### CNN

**Addition — Accuracy**

![CNN Addition Accuracy](Addition-Subtraction/plots/CNN/addition_Accuracy.png)

**Addition — Loss**

![CNN Addition Loss](Addition-Subtraction/plots/CNN/addition_Loss.png)

**Subtraction — Accuracy**

![CNN Subtraction Accuracy](Addition-Subtraction/plots/CNN/subtraction_Accuracy.png)

**Subtraction — Loss**

![CNN Subtraction Loss](Addition-Subtraction/plots/CNN/subtraction_Loss.png)

### RNN

**Addition — Accuracy**

![RNN Addition Accuracy](Addition-Subtraction/plots/RNN/addition_Accuracy.png)

**Addition — Loss**

![RNN Addition Loss](Addition-Subtraction/plots/RNN/addition_Loss.png)

**Subtraction — Accuracy**

![RNN Subtraction Accuracy](Addition-Subtraction/plots/RNN/subtraction_Accuracy.png)

**Subtraction — Loss**

![RNN Subtraction Loss](Addition-Subtraction/plots/RNN/subtraction_Loss.png)

### GRU

**Addition — Accuracy**

![GRU Addition Accuracy](Addition-Subtraction/plots/GRU/addition_Accuracy.png)

**Addition — Loss**

![GRU Addition Loss](Addition-Subtraction/plots/GRU/addition_Loss.png)

**Subtraction — Accuracy**

![GRU Subtraction Accuracy](Addition-Subtraction/plots/GRU/subtraction_Accuracy.png)

**Subtraction — Loss**

![GRU Subtraction Loss](Addition-Subtraction/plots/GRU/subtraction_Loss.png)

## 7.2 Multiplication and Division | ضرب و تقسیم

### CNN

**Division — Accuracy**

![CNN Division Accuracy](Multiplication-Division/plots/CNN/CNN_division_Accuracy.png)

**Division — Loss**

![CNN Division Loss](Multiplication-Division/plots/CNN/CNN_division_Loss.png)

**Multiplication — Accuracy**

![CNN Multiplication Accuracy](Multiplication-Division/plots/CNN/CNN_multiplication_Accuracy.png)

**Multiplication — Loss**

![CNN Multiplication Loss](Multiplication-Division/plots/CNN/CNN_multiplication_Loss.png)

### RNN

**Division — Accuracy**

![RNN Division Accuracy](Multiplication-Division/plots/RNN/RNN_division_Accuracy.png)

**Division — Loss**

![RNN Division Loss](Multiplication-Division/plots/RNN/RNN_division_Loss.png)

**Multiplication — Accuracy**

![RNN Multiplication Accuracy](Multiplication-Division/plots/RNN/RNN_multiplication_Accuracy.png)

**Multiplication — Loss**

![RNN Multiplication Loss](Multiplication-Division/plots/RNN/RNN_multiplication_Loss.png)

### GRU

**Division — Accuracy**

![GRU Division Accuracy](Multiplication-Division/plots/GRU/GRU_division_Accuracy.png)

**Division — Loss**

![GRU Division Loss](Multiplication-Division/plots/GRU/GRU_division_Loss.png)

**Multiplication — Accuracy**

![GRU Multiplication Accuracy](Multiplication-Division/plots/GRU/GRU_multiplication_Accuracy.png)

**Multiplication — Loss**

![GRU Multiplication Loss](Multiplication-Division/plots/GRU/GRU_multiplication_Loss.png)

---

# 8. Results — Addition and Subtraction | نتایج جمع و تفریق

### Standard Test Results | نتایج آزمون عادی

| Architecture | Addition Exact Match | Subtraction Exact Match |
|---|---:|---:|
| CNN | 99.73% | 97.10% |
| RNN | 96.77% | 94.33% |
| GRU | 99.60% | 99.50% |

### Challenge Test Results | نتایج آزمون چالشی

| Architecture | Addition | Subtraction |
|---|---:|---:|
| CNN | 17/20 (85%) | 14/20 (70%) |
| RNN | 13/20 (65%) | 18/20 (90%) |
| GRU | 15/20 (75%) | 19/20 (95%) |

The challenge test evaluates model performance on selected examples designed to test arithmetic behavior.

آزمون چالشی عملکرد مدل‌ها را روی نمونه‌های انتخاب‌شده برای بررسی رفتار محاسباتی آن‌ها ارزیابی می‌کند.

---

# 9. Results — Multiplication and Division | نتایج ضرب و تقسیم

## 9.1 Standard Test Results | نتایج آزمون عادی

| Architecture | Operation | Character Accuracy | Exact Match |
|---|---|---:|---:|
| CNN | Multiplication | 50.07% | 0.27% |
| RNN | Multiplication | 54.08% | 0.50% |
| GRU | Multiplication | 53.67% | 0.57% |
| CNN | Division | 94.15% | 76.87% |
| RNN | Division | 95.12% | 80.30% |
| GRU | Division | 95.46% | 81.77% |

## 9.2 Challenge Test Results | نتایج آزمون چالشی

| Architecture | Operation | Correct Predictions | Exact Match |
|---|---|---:|---:|
| CNN | Multiplication | 0/20 | 0% |
| RNN | Multiplication | 0/20 | 0% |
| GRU | Multiplication | 0/20 | 0% |
| CNN | Division | 8/20 | 40% |
| RNN | Division | 8/20 | 40% |
| GRU | Division | 9/20 | 45% |

### Important Note | نکته مهم

The challenge test is based on 20 manually selected examples per operation. These results provide an additional assessment of model behavior but are not sufficient for a definitive statistical conclusion.

آزمون چالشی شامل ۲۰ نمونه انتخاب‌شده برای هر عملیات است. این آزمون برای بررسی رفتار مدل‌ها روی ورودی‌های هدفمند مفید است، اما برای نتیجه‌گیری آماری قطعی کافی نیست.

---

## 10. Analysis and Discussion | تحلیل نتایج

The results indicate that division was learned more successfully than multiplication by all three architectures.

در این آزمایش، هر سه معماری در یادگیری تقسیم عملکرد بهتری نسبت به ضرب داشتند.

The multiplication models achieved relatively low exact-match accuracy, indicating that character-level prediction alone did not reliably learn the complete multiplication operation.

دقت پایین Exact Match در مدل‌های ضرب نشان می‌دهد که پیش‌بینی کاراکترها به‌تنهایی برای یادگیری دقیق و کامل عملیات ضرب کافی نبوده است.

Among the division models, GRU achieved the highest standard-test and challenge-test exact-match accuracy.

در میان مدل‌های تقسیم، GRU بالاترین دقت Exact Match را در هر دو آزمون عادی و چالشی به دست آورد.

For addition and subtraction, the standard test results were generally high. However, the challenge test showed that performance can vary on selected arithmetic examples.

در جمع و تفریق، نتایج آزمون عادی عموماً بالا بودند؛ بااین‌حال، آزمون چالشی نشان داد که عملکرد مدل‌ها روی برخی نمونه‌های انتخاب‌شده متفاوت است.

---

## 11. Project Structure | ساختار پروژه

```text
Exercise-06/
│
├── README.md
│
├── Addition-Subtraction/
│   ├── Exercise_06_Addition_Subtraction.py
│   ├── Exercise_06_Test_Saved_Models.py
│   ├── models/
│   │   ├── CNN/
│   │   ├── RNN/
│   │   └── GRU/
│   ├── plots/
│   │   ├── CNN/
│   │   ├── RNN/
│   │   └── GRU/
│   └── results/
│
└── Multiplication-Division/
    ├── Exercise_06_Multiplication_Division.py
    ├── Exercise_06_Test_Multiplication_Division.py
    ├── models/
    │   ├── CNN/
    │   ├── RNN/
    │   └── GRU/
    ├── plots/
    │   ├── CNN/
    │   ├── RNN/
    │   └── GRU/
    └── results/
```

---

## 12. Conclusion | نتیجه‌گیری

This assignment provides a comparative experimental study of CNN, RNN, and GRU architectures on character-level arithmetic tasks.

The results show that model performance depends significantly on the type and complexity of the arithmetic operation. GRU achieved the best exact-match performance for division, while multiplication remained challenging for all three architectures.

این تمرین یک مطالعه آزمایشی مقایسه‌ای درباره عملکرد CNN، RNN و GRU در انجام عملیات حسابی مبتنی بر کاراکتر است.

نتایج نشان می‌دهند که نوع عملیات و پیچیدگی محاسبات بر عملکرد مدل‌ها تأثیر قابل‌توجهی دارند. مدل GRU در عملیات تقسیم بهترین دقت Exact Match را به دست آورد، درحالی‌که عملیات ضرب برای هر سه معماری همچنان چالش‌برانگیز بود.

---

**Course:** Deep Learning  
**Assignment:** Exercise 06  
**Author:** Zahra Yazdani
