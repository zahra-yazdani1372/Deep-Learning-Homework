# Exercise 06 — CNN, RNN, and GRU for Arithmetic Operations
# تمرین ششم — پیاده‌سازی عملیات حسابی با CNN، RNN و GRU

## 1. Problem Description | شرح مسئله

**English**

The objective of this assignment is to implement and compare three deep learning architectures: Convolutional Neural Networks (CNN), Recurrent Neural Networks (RNN), and Gated Recurrent Units (GRU).

The architectures are applied to arithmetic tasks involving three-digit numbers.

**فارسی**

هدف این تمرین، پیاده‌سازی و مقایسه سه معماری یادگیری عمیق CNN، RNN و GRU برای انجام عملیات حسابی روی اعداد سه‌رقمی است.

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

## 3. Input and Output Representation | نمایش ورودی و خروجی

The input consists of two three-digit numbers and an arithmetic operator.

ورودی شامل دو عدد سه‌رقمی و یک عملگر ریاضی است.

### Addition and Subtraction

- Input: 7 characters
- Output: 4 characters

### Multiplication and Division

- Input: 7 characters
- Output: 6 characters

For division, the output contains the three-digit quotient followed by the three-digit remainder.

در عملیات تقسیم، سه کاراکتر اول خروجی نشان‌دهنده خارج‌قسمت و سه کاراکتر بعدی نشان‌دهنده باقی‌مانده هستند.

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

## 5. Dataset and Training | داده‌ها و آموزش

For each operation:

- Training samples: 30,000
- Validation samples: 3,000
- Testing samples: 3,000
- Maximum epochs: 30
- Batch size: 128
- Optimizer: Adam
- Loss function: Categorical Crossentropy

برای هر عملیات، مجموعه داده آموزشی، اعتبارسنجی و آزمون به‌صورت مستقل تولید شده است.

Early Stopping and ReduceLROnPlateau callbacks were used during training.

در فرایند آموزش از Early Stopping و ReduceLROnPlateau استفاده شده است.

## 6. Evaluation Metrics | معیارهای ارزیابی

- Character Accuracy
- Exact Match Accuracy
- Test Loss
- Training Time

علاوه بر ارزیابی معمول، یک آزمون چالشی مستقل با ورودی‌های هدفمند نیز برای بررسی عملکرد مدل‌ها روی نمونه‌های جدید انجام شده است.

## 7. Results — Multiplication and Division | نتایج ضرب و تقسیم

### Standard Test Results | نتایج آزمون عادی

| Architecture | Operation | Character Accuracy | Exact Match |
|---|---|---:|---:|
| CNN | Multiplication | 50.07% | 0.27% |
| RNN | Multiplication | 54.08% | 0.50% |
| GRU | Multiplication | 53.67% | 0.57% |
| CNN | Division | 94.15% | 76.87% |
| RNN | Division | 95.12% | 80.30% |
| GRU | Division | 95.46% | 81.77% |

### Challenge Test Results | نتایج آزمون چالشی

| Architecture | Operation | Correct Predictions | Exact Match |
|---|---|---:|---:|
| CNN | Multiplication | 0/20 | 0% |
| RNN | Multiplication | 0/20 | 0% |
| GRU | Multiplication | 0/20 | 0% |
| CNN | Division | 8/20 | 40% |
| RNN | Division | 8/20 | 40% |
| GRU | Division | 9/20 | 45% |

**Important Note | نکته مهم**

The challenge test is based on 20 manually selected examples per operation. These results provide an additional assessment of model behavior but are not sufficient for a definitive statistical conclusion.

آزمون چالشی شامل ۲۰ نمونه انتخاب‌شده برای هر عملیات است. این آزمون برای بررسی رفتار مدل‌ها روی ورودی‌های هدفمند مفید است، اما برای نتیجه‌گیری آماری قطعی کافی نیست.

## 8. Analysis and Discussion | تحلیل نتایج

The results indicate that division was learned more successfully than multiplication by all three architectures.

در این آزمایش، هر سه معماری در یادگیری تقسیم عملکرد بهتری نسبت به ضرب داشتند.

The multiplication models achieved relatively low exact-match accuracy, indicating that character-level prediction alone did not reliably learn the complete multiplication operation.

دقت پایین Exact Match در مدل‌های ضرب نشان می‌دهد که پیش‌بینی کاراکترها به‌تنهایی برای یادگیری دقیق و کامل عملیات ضرب کافی نبوده است.

Among the division models, GRU achieved the highest standard-test and challenge-test exact-match accuracy.

در میان مدل‌های تقسیم، GRU بالاترین دقت Exact Match را در هر دو آزمون عادی و چالشی به دست آورد.

## 9. Project Structure | ساختار پروژه

- `Addition-Subtraction/`: Models and experiments for addition and subtraction / مدل‌ها و آزمایش‌های جمع و تفریق
- `Multiplication-Division/`: Models and experiments for multiplication and division / مدل‌ها و آزمایش‌های ضرب و تقسیم
- `figures/`: Comparative plots / نمودارهای مقایسه‌ای
- `results/`: Evaluation tables and CSV files / جداول و فایل‌های نتایج

## 10. Conclusion | نتیجه‌گیری

This assignment provides a comparative experimental study of CNN, RNN, and GRU architectures on character-level arithmetic tasks.

این تمرین یک مطالعه آزمایشی مقایسه‌ای درباره عملکرد CNN، RNN و GRU در انجام عملیات حسابی مبتنی بر کاراکتر است. نتایج نشان می‌دهند که نوع عملیات و پیچیدگی محاسبات بر عملکرد مدل‌ها تأثیر قابل‌توجهی دارند.

---
**Course:** Deep Learning  
**Assignment:** Exercise 06  
**Author:** Zahra Yazdani
