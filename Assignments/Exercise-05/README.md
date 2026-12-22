# Exercise 05 — Character-Level Arithmetic Using MLP
# تمرین پنجم — انجام عملیات جمع و تفریق در سطح کاراکتر با شبکه MLP

---

## 1. Overview | معرفی پروژه

### English

The objective of this assignment is to develop and train Multi-Layer Perceptron (MLP) models to perform three-digit addition and subtraction using character-level representations.

Instead of treating numbers as conventional numerical values, each arithmetic expression is represented as a sequence of individual characters. The neural network learns to map a seven-character input sequence to a four-character output sequence.

Two independent MLP models were developed and trained: one for addition and one for subtraction.

### فارسی

هدف این تمرین، طراحی و آموزش شبکه‌های عصبی از نوع MLP برای انجام عملیات جمع و تفریق اعداد سه‌رقمی با استفاده از نمایش کاراکتری است.

در این روش، اعداد به‌صورت مقادیر عددی معمول به شبکه داده نمی‌شوند، بلکه هر عبارت ریاضی به‌عنوان مجموعه‌ای از کاراکترهای مجزا نمایش داده می‌شود. شبکه باید یک ورودی هفت‌کاراکتری را دریافت کرده و خروجی چهارکاراکتری متناظر را تولید کند.

در این پروژه دو مدل مستقل MLP طراحی و آموزش داده شده‌اند: یک مدل برای جمع و یک مدل برای تفریق.

---

## 2. Problem Definition | تعریف مسئله

### Input and Output Representation | ساختار ورودی و خروجی

| Parameter | Description |
|---|---|
| Input length | 7 characters |
| Output length | 4 characters |
| Input format | Three-digit number + operator + three-digit number |
| Output format | Four-character result |
| Character encoding | One-hot encoding |
| Operations | Addition (+), Subtraction (-) |
| Neural network | Multi-Layer Perceptron (MLP) |

در این مسئله، ورودی از دو عدد سه‌رقمی و یک عملگر ریاضی تشکیل شده است.

- طول ورودی: ۷ کاراکتر
- طول خروجی: ۴ کاراکتر
- روش نمایش: One-hot Encoding
- عملیات موردنظر: جمع و تفریق

### Examples | مثال‌ها

| Input | Expected Output | Operation |
|---|---|---|
| `125+234` | `0359` | Addition |
| `125-234` | `-109` | Subtraction |
| `500-250` | `0250` | Subtraction |
| `999+999` | `1998` | Addition |
| `100-999` | `-899` | Subtraction |

**Important:** Negative subtraction results are represented using a minus sign followed by three digits.

**نکته:** در صورتی که حاصل تفریق منفی باشد، علامت منفی به‌عنوان اولین کاراکتر خروجی در نظر گرفته می‌شود.

---

## 3. Dataset Generation | تولید مجموعه داده

### English

The dataset was generated programmatically using Python and NumPy.

Addition and subtraction were treated as two independent learning tasks. Separate datasets were generated for each operation.

| Dataset | Number of Samples |
|---|---:|
| Addition Training | 50,000 |
| Addition Testing | 5,000 |
| Subtraction Training | 50,000 |
| Subtraction Testing | 5,000 |

### فارسی

مجموعه داده با استفاده از Python و NumPy به‌صورت برنامه‌نویسی‌شده تولید شده است.

عملیات جمع و تفریق به‌عنوان دو مسئله یادگیری مستقل در نظر گرفته شده‌اند و برای هر عملیات مجموعه داده جداگانه‌ای تولید شده است.

- ۵۰٬۰۰۰ نمونه آموزشی برای جمع
- ۵٬۰۰۰ نمونه آزمایشی برای جمع
- ۵۰٬۰۰۰ نمونه آموزشی برای تفریق
- ۵٬۰۰۰ نمونه آزمایشی برای تفریق

در مجموع، ۱۱۰٬۰۰۰ نمونه برای آموزش و آزمون دو مدل تولید شده است.

---

## 4. Data Preprocessing | پیش‌پردازش داده‌ها

### English

One-hot encoding was used to convert character sequences into numerical representations.

The character vocabulary contains:

`0123456789+-`

Each input is represented as a matrix with the shape:

`(7, 12)`

Each output is represented as a matrix with the shape:

`(4, 12)`

### فارسی

برای تبدیل کاراکترها به داده‌های قابل پردازش توسط شبکه عصبی، از روش One-hot Encoding استفاده شده است.

مجموعه کاراکترهای مورد استفاده شامل ارقام صفر تا نه و دو عملگر جمع و تفریق است.

ابعاد نمایش ورودی برابر با `(7, 12)` و ابعاد نمایش خروجی برابر با `(4, 12)` است.

---

## 5. MLP Architecture | معماری شبکه عصبی

### English

The Multi-Layer Perceptron architecture consists of the following layers:

1. Input layer
2. Flatten layer
3. Dense layer with 256 neurons and ReLU activation
4. Dense layer with 256 neurons and ReLU activation
5. Output Dense layer
6. Reshape layer
7. Softmax activation

The network predicts each output character independently through a categorical probability distribution.

Two independent models were implemented:

- Addition MLP
- Subtraction MLP

### فارسی

معماری شبکه MLP از لایه‌های زیر تشکیل شده است:

۱. لایه ورودی  
۲. لایه Flatten برای تبدیل ماتریس ورودی به بردار  
۳. لایه Dense با ۲۵۶ نورون و تابع فعال‌سازی ReLU  
۴. لایه Dense با ۲۵۶ نورون و تابع فعال‌سازی ReLU  
۵. لایه Dense خروجی  
۶. لایه Reshape  
۷. تابع فعال‌سازی Softmax  

شبکه برای هر موقعیت خروجی، احتمال تعلق کاراکتر به هر یک از کلاس‌های موجود را پیش‌بینی می‌کند.

دو مدل مستقل برای انجام عملیات جمع و تفریق پیاده‌سازی شده‌اند.

---

## 6. Training Configuration | تنظیمات آموزش

| Parameter | Value |
|---|---|
| Framework | TensorFlow / Keras |
| Architecture | MLP |
| Hidden layers | 2 |
| Neurons per hidden layer | 256 |
| Activation function | ReLU |
| Output activation | Softmax |
| Loss function | Categorical Crossentropy |
| Optimizer | Adam |
| Evaluation | Character Accuracy, Exact Match Accuracy |

هر دو مدل با استفاده از TensorFlow و Keras آموزش داده شده‌اند.

---

## 7. Experimental Results | نتایج آزمایش

### English

The trained models were evaluated on separate test datasets.

Two evaluation metrics were used:

- **Character Accuracy:** Measures the percentage of correctly predicted individual characters.
- **Exact Match Accuracy:** Measures the percentage of samples for which all output characters are predicted correctly.

### فارسی

مدل‌های آموزش‌دیده با استفاده از مجموعه داده آزمون مستقل ارزیابی شده‌اند.

دو معیار برای ارزیابی عملکرد مدل‌ها استفاده شده است:

- **Character Accuracy:** درصد کاراکترهایی که به‌درستی پیش‌بینی شده‌اند.
- **Exact Match Accuracy:** درصد نمونه‌هایی که تمام کاراکترهای خروجی آن‌ها به‌طور کامل صحیح پیش‌بینی شده‌اند.

### Evaluation Summary | خلاصه نتایج

| Operation | Character Accuracy | Exact Match Accuracy |
|---|---:|---:|
| Addition | 100% | 100% |
| Subtraction | 99.97% | 99.88% |

این مقادیر، نتایج ارزیابی گزارش‌شده برای مدل‌های ذخیره‌شده هستند. برای مشاهده مقادیر دقیق ارزیابی مجدد، فایل CSV خلاصه نتایج در بخش بعدی قرار گرفته است.

---

## 8. Results and Visualizations | نتایج و نمودارها

### 8.1 Test Accuracy Comparison | مقایسه دقت آزمون

The following figure compares Character Accuracy and Exact Match Accuracy for addition and subtraction.

نمودار زیر مقایسه دقت کاراکتری و دقت تطابق کامل را برای دو عملیات جمع و تفریق نمایش می‌دهد.

![Exercise 05 Test Accuracy Comparison](figures/Exercise_05_Test_Accuracy.png)

### 8.2 Test Loss Comparison | مقایسه خطای آزمون

The following figure presents the test loss of the two trained models.

نمودار زیر مقدار خطای آزمون دو مدل آموزش‌دیده را نشان می‌دهد.

![Exercise 05 Test Loss Comparison](figures/Exercise_05_Test_Loss.png)

---

## 9. Detailed Evaluation Files | فایل‌های ارزیابی

The evaluation results are available in CSV format for further inspection and analysis.

نتایج ارزیابی به‌صورت فایل CSV ذخیره شده‌اند تا امکان بررسی دقیق‌تر و تحلیل داده‌ها وجود داشته باشد.

| File | Description |
|---|---|
| [Exercise_05_Evaluation_Summary.csv](results/Exercise_05_Evaluation_Summary.csv) | Summary of evaluation metrics / خلاصه معیارهای ارزیابی |
| [Exercise_05_Detailed_Predictions.csv](results/Exercise_05_Detailed_Predictions.csv) | Individual predictions and expected outputs / پیش‌بینی‌های مدل و پاسخ‌های صحیح |

The detailed predictions file includes:

- Operation
- Input expression
- Expected output
- Predicted output
- Correct prediction status

فایل پیش‌بینی‌های تفصیلی شامل نوع عملیات، عبارت ورودی، پاسخ مورد انتظار، پاسخ پیش‌بینی‌شده و وضعیت صحت پیش‌بینی است.

---

## 10. Trained Models | مدل‌های آموزش‌دیده

The trained models are provided in Keras format.

مدل‌های آموزش‌دیده با فرمت Keras در مخزن قرار گرفته‌اند.

| Model | Description |
|---|---|
| [Addition_MLP_Model.keras](Addition_MLP_Model.keras) | Trained MLP model for addition / مدل آموزش‌دیده جمع |
| [Subtraction_MLP_Model.keras](Subtraction_MLP_Model.keras) | Trained MLP model for subtraction / مدل آموزش‌دیده تفریق |

These models can be loaded using TensorFlow/Keras without repeating the training process.

این مدل‌ها را می‌توان با استفاده از TensorFlow و Keras بارگذاری و استفاده کرد، بدون اینکه نیاز به آموزش مجدد باشد.

---

## 11. Source Code | کد منبع

The complete implementation is available in the following Python file:

کد کامل پیاده‌سازی در فایل زیر قرار دارد:

[Exercise_05_MLP_Character_Arithmetic.py](Exercise_05_MLP_Character_Arithmetic.py)

The evaluation and results-generation script is also available:

فایل استخراج نتایج و ارزیابی مجدد مدل‌ها:

[Exercise_05_Generate_Results.py](Exercise_05_Generate_Results.py)

---

## 12. Project Structure | ساختار پروژه

```text
Exercise-05/
│
├── README.md
│
├── Exercise_05_MLP_Character_Arithmetic.py
├── Exercise_05_Generate_Results.py
│
├── Addition_MLP_Model.keras
├── Subtraction_MLP_Model.keras
│
├── figures/
│   ├── Exercise_05_Test_Accuracy.png
│   └── Exercise_05_Test_Loss.png
│
└── results/
    ├── Exercise_05_Evaluation_Summary.csv
    └── Exercise_05_Detailed_Predictions.csv
```

---

## 13. Technologies Used | فناوری‌های استفاده‌شده

- Python
- NumPy
- TensorFlow
- Keras
- Matplotlib
- CSV

---

## 14. Conclusion | نتیجه‌گیری

### English

This assignment demonstrates the application of Multi-Layer Perceptron networks to character-level arithmetic tasks.

The results show that MLP models can learn three-digit addition and subtraction from character sequences. The comparison between Character Accuracy and Exact Match Accuracy also demonstrates the importance of evaluating the complete predicted sequence rather than individual characters alone.

### فارسی

این تمرین کاربرد شبکه‌های عصبی چندلایه MLP را در یادگیری عملیات حسابی مبتنی بر توالی کاراکترها نشان می‌دهد.

نتایج به‌دست‌آمده بیانگر آن است که مدل‌های MLP می‌توانند عملیات جمع و تفریق اعداد سه‌رقمی را از طریق نمایش کاراکتری یاد بگیرند. همچنین مقایسه دو معیار Character Accuracy و Exact Match Accuracy اهمیت ارزیابی کل رشته خروجی را در کنار صحت تک‌تک کاراکترها نشان می‌دهد.

---

## 15. Author and Course Information | اطلاعات درس و نویسنده

**Course:** Deep Learning  
**Assignment:** Exercise 05  
**Author:** Zahra Yazdani  
**Repository:** [Deep-Learning-Homework](https://github.com/zahra-yazdani1372/Deep-Learning-Homework)

