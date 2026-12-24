# Exercise 01 — Calculating Parameters in a Multilayer Perceptron (MLP)
# تمرین اول — محاسبه پارامترها در پرسپترون چندلایه (MLP)

> **Language / زبان:** English + فارسی  
> **Scope / دامنه:** MLP parameter counting, trainable and non-trainable variables, hyperparameters, optimizer states, and model-complexity measures.

---

## 1. Aim | هدف

**English.** This exercise explains how to calculate the number of parameters in a Multilayer Perceptron (MLP), how to distinguish different quantities associated with a neural network, and how architecture choices affect model size and computational cost. It also discusses how parameters and hyperparameters can be counted, measured, or reported in practice.

**فارسی.** هدف این تمرین، یادگیری روش محاسبه تعداد پارامترهای یک شبکه پرسپترون چندلایه (MLP)، شناخت تفاوت انواع متغیرها و کمیت‌های مرتبط با شبکه عصبی و بررسی تأثیر معماری بر اندازه و هزینه محاسباتی مدل است. همچنین روش شمارش و گزارش پارامترها، ابرپارامترها و وضعیت‌های داخلی بهینه‌ساز توضیح داده می‌شود.

**Important distinction | نکته مهم:** Counting parameters is an arithmetic task once the architecture and layer configurations are known. Choosing the best architecture is a model-selection problem and must be guided by validation performance, generalization, and resource constraints [R1–R5, R8–R10].

پس از مشخص شدن معماری و تنظیمات لایه‌ها، شمارش پارامترها یک محاسبه ریاضی است؛ اما انتخاب معماری مناسب مسئله‌ای جداگانه است و باید با داده اعتبارسنجی، تعمیم‌پذیری و محدودیت منابع انجام شود [R1–R5, R8–R10].

---

## 2. MLP structure | ساختار شبکه MLP

**English.** A fully connected MLP contains an input layer, one or more hidden layers, and an output layer. Each neuron in a Dense layer receives a connection from every unit in the preceding layer.

**فارسی.** یک شبکه MLP تمام‌متصل از لایه ورودی، یک یا چند لایه پنهان و یک لایه خروجی تشکیل می‌شود. در لایه Dense، هر نورون به تمام نورون‌های لایه قبلی متصل است.

![A fully connected MLP with 4 input features, 3 hidden neurons, and 2 output neurons](figures/mlp_4_3_2_architecture.png)

*Figure 1. Original explanatory diagram of a 4–3–2 MLP. شکل ۱. نمودار آموزشیِ طراحی‌شده برای نمایش یک شبکه ۴–۳–۲.*

---

## 3. What does “parameter” mean? | منظور از پارامتر چیست؟

The word *parameter* is sometimes used loosely. For accurate reporting, the following categories must be separated.

واژه «پارامتر» گاهی به‌صورت کلی برای چند مفهوم متفاوت به‌کار می‌رود. برای گزارش علمی دقیق، باید دسته‌های زیر را از هم جدا کرد.

### 3.1 Trainable model parameters | پارامترهای قابل‌آموزش مدل

These are model variables updated through gradient-based optimization during training.

این متغیرها در طول آموزش و با استفاده از گرادیان و الگوریتم بهینه‌سازی به‌روزرسانی می‌شوند.

- **Weights (W) | وزن‌ها:** coefficients associated with connections between neurons.
- **Biases (b) | بایاس‌ها:** offsets added to the weighted sum of each output unit.
- **Batch Normalization scale and offset (γ, β) | ضریب مقیاس و انتقال در Batch Normalization:** trainable variables when `scale=True` and `center=True`.

For a standard Dense layer with bias enabled, the trainable parameters are its kernel (weight matrix) and bias vector [R6].

در یک لایه Dense استاندارد که بایاس دارد، ماتریس وزن و بردار بایاس پارامترهای قابل‌آموزش هستند [R6].

### 3.2 Non-trainable model variables | متغیرهای غیرقابل‌آموزش مدل

These variables are included in the model state, but they are not updated by gradient descent.

این متغیرها بخشی از وضعیت مدل هستند، اما با گرادیان‌کاهشی آموزش داده نمی‌شوند.

Examples:
- Batch Normalization moving mean.
- Batch Normalization moving variance.
- Weights of a frozen layer (a layer whose `trainable` attribute is set to `False`).

مثال‌ها:
- میانگین متحرک در Batch Normalization؛
- واریانس متحرک در Batch Normalization؛
- وزن‌های لایه‌ای که فریز شده و ویژگی `trainable=False` دارد.

**Important:** Batch Normalization's moving mean and moving variance are updated during training using moving averages, but they are classified as non-trainable because they are not optimized by backpropagation. Its γ and β variables are trainable by default [R6].

**نکته:** میانگین و واریانس متحرک Batch Normalization در زمان آموزش با میانگین‌گیری متحرک تغییر می‌کنند، اما چون با پس‌انتشار خطا و گرادیان بهینه نمی‌شوند، در گروه متغیرهای غیرقابل‌آموزش قرار می‌گیرند. در حالت پیش‌فرض، γ و β قابل‌آموزش‌اند [R6].

### 3.3 Hyperparameters | ابرپارامترها

Hyperparameters control the architecture or training procedure. They are selected before training or tuned using validation data or an optimization procedure [R1, R2, R3, R4, R5, R8, R9, R10].

ابرپارامترها ساختار شبکه یا روند آموزش را کنترل می‌کنند. این مقادیر پیش از آموزش تعیین می‌شوند یا با استفاده از داده اعتبارسنجی و روش‌های بهینه‌سازی تنظیم می‌شوند [R1, R2, R3, R4, R5, R8, R9, R10].

| Hyperparameter / ابرپارامتر | Meaning / مفهوم |
|---|---|
| Number of layers / تعداد لایه‌ها | Network depth / عمق شبکه |
| Units per layer / تعداد نورون‌ها | Layer width / عرض لایه |
| Learning rate / نرخ یادگیری | Optimizer step size / اندازه گام بهینه‌ساز |
| Batch size / اندازه دسته | Samples per training update / تعداد نمونه در هر به‌روزرسانی |
| Epochs / تعداد epoch | Number of passes through training data / تعداد دفعات عبور از داده آموزش |
| Activation function / تابع فعال‌ساز | Nonlinear transformation / تبدیل غیرخطی |
| Dropout rate / نرخ دراپ‌اوت | Fraction of units dropped during training / نسبت نورون‌های غیرفعال‌شده موقت |
| L1/L2 coefficient / ضریب منظم‌سازی | Strength of regularization / شدت منظم‌سازی |
| Optimizer choice / انتخاب بهینه‌ساز | SGD, Adam, RMSprop, etc. / نوع الگوریتم بهینه‌سازی |

**Do hyperparameters have a parameter count?** Not in the same sense as model weights. A hyperparameter configuration is usually reported as a list of selected values, not added to `model.count_params()`. The number of hyperparameters being tuned can be counted as the number of independent configuration variables in the search space.

**آیا ابرپارامترها تعداد پارامتر دارند؟** نه به معنای تعداد وزن‌ها و بایاس‌های مدل. ابرپارامترها معمولاً به‌صورت مجموعه‌ای از مقادیر انتخاب‌شده گزارش می‌شوند و به خروجی `model.count_params()` اضافه نمی‌شوند. تعداد ابرپارامترهای مورد جست‌وجو برابر تعداد متغیرهای مستقل تعریف‌شده در فضای جست‌وجو است.

### 3.4 Optimizer state | وضعیت داخلی بهینه‌ساز

Some optimizers create additional variables to keep track of the optimization process. These are **optimizer-state variables**, not model parameters.

برخی بهینه‌سازها متغیرهای داخلی اضافه‌ای برای نگهداری اطلاعات روند بهینه‌سازی ایجاد می‌کنند. این متغیرها «وضعیت داخلی بهینه‌ساز» هستند و پارامترهای خود مدل محسوب نمی‌شوند.

- **SGD without momentum:** usually no per-parameter momentum buffer.
- **SGD with momentum:** typically one velocity/momentum value per trainable parameter.
- **Adam:** typically two state values per trainable parameter: first-moment estimate `m` and second-moment estimate `v`. Implementations may also maintain scalar counters such as the iteration number.

- **SGD بدون مومنتوم:** معمولاً برای هر پارامتر مدل، بافر مومنتوم جداگانه ندارد.
- **SGD با مومنتوم:** معمولاً برای هر پارامتر قابل‌آموزش یک مقدار سرعت/مومنتوم نگه می‌دارد.
- **Adam:** معمولاً برای هر پارامتر قابل‌آموزش دو مقدار داخلی نگه می‌دارد: تخمین گشتاور اول `m` و تخمین گشتاور دوم `v`. ممکن است شمارنده‌هایی مانند شماره تکرار نیز وجود داشته باشند.

For `N` trainable model parameters:
- SGD with momentum: approximately `N` momentum-state values.
- Adam: approximately `2N` moment-state values, plus small scalar state variables.

برای `N` پارامتر قابل‌آموزش:
- SGD همراه مومنتوم: تقریباً `N` مقدار وضعیت مومنتوم؛
- Adam: تقریباً `2N` مقدار وضعیت گشتاور، به‌علاوه چند متغیر اسکالر کوچک.

The exact optimizer-state count depends on the optimizer implementation, options, precision, and whether optimizer slots have been created. Therefore, inspect the actual optimizer variables rather than assuming a universal exact count.

تعداد دقیق متغیرهای بهینه‌ساز به پیاده‌سازی، تنظیمات، دقت عددی و ایجاد شدن slotها بستگی دارد. بنابراین برای شمارش دقیق باید متغیرهای واقعی بهینه‌ساز بررسی شوند.

**Approximate storage calculation | محاسبه تقریبی حافظه ذخیره‌سازی**

If a tensor contains `N` values and each value uses `b` bits, its raw storage is:

اگر یک tensor شامل `N` مقدار باشد و هر مقدار با `b` بیت ذخیره شود، حافظه خام آن برابر است با:

\[
\text{Storage in bytes}=N\times\frac{b}{8}
\]

For example, 100,000 FP32 parameters require approximately 400,000 bytes (about 0.4 MB in decimal units) for the parameter values alone. This excludes gradients, optimizer states, activations, framework overhead, and temporary tensors.

برای مثال، ۱۰۰٬۰۰۰ پارامتر با دقت FP32 تقریباً ۴۰۰٬۰۰۰ بایت (حدود ۰٫۴ مگابایت بر مبنای ده‌دهی) برای خود مقادیر پارامترها نیاز دارند. این مقدار شامل گرادیان‌ها، وضعیت بهینه‌ساز، فعال‌سازی‌ها، سربار فریم‌ورک و tensorهای موقت نیست.

### 3.5 Complexity and performance measures | معیارهای پیچیدگی و عملکرد

These are important measurements, but they are not model parameters:

این معیارها مهم‌اند، اما پارامتر مدل نیستند:

- **FLOPs:** number of floating-point operations.
- **MACs:** number of multiply–accumulate operations.
- **Memory footprint:** storage needed for weights, optimizer state, activations, and other tensors.
- **Latency:** time required for inference.
- **Accuracy / loss:** predictive performance measures.

- **FLOPs:** تعداد عملیات ممیز شناور؛
- **MACs:** تعداد عملیات ضرب و جمع انباشته؛
- **حافظه مصرفی:** حافظه موردنیاز برای وزن‌ها، وضعیت بهینه‌ساز، فعال‌سازی‌ها و tensorهای دیگر؛
- **تأخیر (Latency):** زمان موردنیاز برای پیش‌بینی؛
- **دقت و خطا:** معیارهای عملکرد پیش‌بینی.

Model compression reviews discuss pruning, quantization, low-rank decomposition, and knowledge distillation as ways to reduce storage or computational requirements [R4, R6, R7, R8].

مرورهای فشرده‌سازی مدل، روش‌هایی مانند هرس، کوانتیزه‌سازی، تجزیه کم‌رتبه و تقطیر دانش را برای کاهش حافظه یا هزینه محاسباتی بررسی می‌کنند [R4, R6, R7, R8].

![Different quantities associated with a neural network](figures/parameter_categories.png)

*Figure 2. Original summary of model parameters, non-trainable state, hyperparameters, optimizer state, and performance measures. شکل ۲. دسته‌بندی آموزشی انواع متغیرها و معیارهای مرتبط با شبکه عصبی.*

---

## 4. Counting parameters in a Dense layer | محاسبه پارامترهای لایه Dense

Let:
- \(n_{l-1}\): number of units in the previous layer.
- \(n_l\): number of units in the current layer.

فرض کنیم:
- \(n_{l-1}\): تعداد نورون‌های لایه قبلی؛
- \(n_l\): تعداد نورون‌های لایه فعلی.

### 4.1 Weights | وزن‌ها

Each current-layer neuron receives one weight from every neuron in the previous layer:

هر نورون لایه فعلی از تمام نورون‌های لایه قبلی یک وزن دریافت می‌کند:

\[
N_W=n_{l-1}\times n_l
\]

### 4.2 Biases | بایاس‌ها

If bias is enabled, each current-layer neuron has one bias:

اگر بایاس فعال باشد، هر نورون لایه فعلی یک بایاس دارد:

\[
N_b=n_l
\]

### 4.3 Total trainable parameters | کل پارامترهای قابل‌آموزش

\[
P_l=N_W+N_b
\]

\[
\boxed{P_l=n_{l-1}n_l+n_l=(n_{l-1}+1)n_l}
\]

If `use_bias=False`:

اگر `use_bias=False` باشد:

\[
\boxed{P_l=n_{l-1}n_l}
\]

For an MLP with \(L\) Dense layers:

برای شبکه‌ای با \(L\) لایه Dense:

\[
\boxed{P_{\mathrm{total}}=\sum_{l=1}^{L}(n_{l-1}+1)n_l}
\]

This formula assumes a bias vector in every Dense layer. The input features themselves are not trainable parameters, and standard activations such as ReLU and Softmax do not add trainable parameters.

این فرمول وجود بایاس در تمام لایه‌های Dense را فرض می‌کند. ویژگی‌های ورودی به‌خودی‌خود پارامتر قابل‌آموزش نیستند و توابع فعال‌ساز استاندارد مانند ReLU و Softmax نیز پارامتر قابل‌آموزش اضافه نمی‌کنند.

---

## 5. Worked example: 4–3–2 MLP | مثال محاسباتی شبکه ۴–۳–۲

Consider a network with four input features, three hidden neurons, and two output neurons.

شبکه‌ای را در نظر بگیریم که چهار ویژگی ورودی، سه نورون پنهان و دو نورون خروجی دارد.

![4-3-2 MLP architecture](figures/mlp_4_3_2_architecture.png)

**Input-to-hidden layer | لایه ورودی به پنهان**

\[
N_W=4\times3=12
\]

\[
N_b=3
\]

\[
P_1=12+3=15
\]

**Hidden-to-output layer | لایه پنهان به خروجی**

\[
N_W=3\times2=6
\]

\[
N_b=2
\]

\[
P_2=6+2=8
\]

![Weights and biases count](figures/weights_biases_count.png)

\[
P_{\mathrm{total}}=15+8=\boxed{23}
\]

Therefore, the 4–3–2 MLP has **23 trainable parameters**.

بنابراین شبکه ۴–۳–۲ دارای **۲۳ پارامتر قابل‌آموزش** است.

---

## 6. Larger example: 784–128–64–10 | مثال بزرگ‌تر

For an MNIST MLP with 784 input features, hidden layers of 128 and 64 units, and 10 output units:

برای یک MLP جهت طبقه‌بندی MNIST با ۷۸۴ ویژگی ورودی، دو لایه پنهان با ۱۲۸ و ۶۴ نورون و ۱۰ نورون خروجی:

\[
P_1=(784+1)\times128=100,480
\]

\[
P_2=(128+1)\times64=8,256
\]

\[
P_3=(64+1)\times10=650
\]

\[
P_{\mathrm{total}}=100,480+8,256+650
\]

\[
\boxed{P_{\mathrm{total}}=109,386}
\]

The number of parameters is determined by the dimensions of adjacent layers, not by the number of training images.

تعداد پارامترها از ابعاد لایه‌های مجاور به دست می‌آید، نه از تعداد تصاویر آموزشی.

---

## 7. Counting other common layer parameters | شمارش پارامترهای لایه‌های رایج دیگر

The Dense formula cannot be applied to every layer. The correct method is to inspect the trainable and non-trainable tensors created by each layer.

فرمول Dense را نمی‌توان برای همه لایه‌ها استفاده کرد. روش صحیح این است که tensorهای قابل‌آموزش و غیرقابل‌آموزش ایجادشده توسط هر لایه بررسی شوند.

### 7.1 Batch Normalization | نرمال‌سازی دسته‌ای

For a normalized feature dimension of size \(F\), with the default `scale=True`, `center=True`, and `track_running_stats` behavior:

برای بعد ویژگی با اندازه \(F\)، در حالت پیش‌فرض که scale و center فعال هستند:

Trainable:
\[
N_{\mathrm{trainable}}=F_{\gamma}+F_{\beta}=2F
\]

Non-trainable:
\[
N_{\mathrm{nontrainable}}=F_{\mathrm{moving\ mean}}+F_{\mathrm{moving\ variance}}=2F
\]

Total stored variables:
\[
N_{\mathrm{BN}}=4F
\]

Example: if \(F=64\), then 128 trainable values, 128 non-trainable values, and 256 total stored values.

مثال: اگر \(F=64\) باشد، ۱۲۸ مقدار قابل‌آموزش، ۱۲۸ مقدار غیرقابل‌آموزش و در مجموع ۲۵۶ متغیر ذخیره‌شده خواهیم داشت.

If `scale=False`, gamma is absent; if `center=False`, beta is absent. The exact count must reflect these options [R6].

اگر `scale=False` باشد، گاما وجود ندارد و اگر `center=False` باشد، بتا حذف می‌شود. شمارش دقیق باید این تنظیمات را در نظر بگیرد [R6].

### 7.2 Layer Normalization | نرمال‌سازی لایه‌ای

For a normalized shape containing \(F\) elements, when both scale and center are enabled:

برای شکل نرمال‌سازی شامل \(F\) عنصر، در صورت فعال بودن scale و center:

\[
N_{\mathrm{trainable}}=F_{\gamma}+F_{\beta}=2F
\]

Unlike Batch Normalization, standard Layer Normalization does not maintain moving mean and moving variance variables.

برخلاف Batch Normalization، لایه Layer Normalization استاندارد میانگین و واریانس متحرک نگهداری نمی‌کند.

### 7.3 Embedding layer | لایه تعبیه‌سازی

For vocabulary size \(V\) and embedding dimension \(D\):

برای اندازه واژگان \(V\) و بعد embedding برابر \(D\):

\[
\boxed{P_{\mathrm{Embedding}}=V\times D}
\]

Example: \(V=10,000\), \(D=128\):

\[
P=10,000\times128=1,280,000
\]

### 7.4 Conv2D layer | لایه کانولوشن دوبعدی

For a standard Conv2D layer with kernel height \(K_h\), kernel width \(K_w\), input channels \(C_{in}\), and output filters \(C_{out}\):

برای Conv2D استاندارد با ارتفاع کرنل \(K_h\)، عرض کرنل \(K_w\)، تعداد کانال ورودی \(C_{in}\) و تعداد فیلتر خروجی \(C_{out}\):

\[
\boxed{P=(K_hK_wC_{in}+1)C_{out}}
\]

This formula assumes one bias per output filter and `groups=1`.

این فرمول وجود یک بایاس برای هر فیلتر خروجی و حالت `groups=1` را فرض می‌کند.

If bias is disabled:

در صورت غیرفعال بودن بایاس:

\[
P=K_hK_wC_{in}C_{out}
\]

### 7.5 Simple RNN | شبکه بازگشتی ساده

For input dimension \(D\) and hidden units \(H\), a standard SimpleRNN with one bias vector has:

برای بعد ورودی \(D\) و تعداد واحد پنهان \(H\)، در SimpleRNN استاندارد با یک بردار بایاس:

\[
\boxed{P=DH+H^2+H}
\]

The terms correspond to input weights, recurrent weights, and biases.

سه بخش فرمول به‌ترتیب مربوط به وزن‌های ورودی، وزن‌های بازگشتی و بایاس‌ها هستند.

### 7.6 LSTM | لایه حافظه بلندمدت کوتاه‌مدت

For input dimension \(D\) and hidden units \(H\), a common LSTM implementation with four gates and one bias vector per gate has:

برای بعد ورودی \(D\) و تعداد واحد پنهان \(H\)، در پیاده‌سازی رایج LSTM با چهار دروازه و یک بردار بایاس برای هر دروازه:

\[
\boxed{P=4(DH+H^2+H)}
\]

Some implementations use different bias layouts. Always verify the framework's actual tensor shapes.

برخی پیاده‌سازی‌ها چیدمان متفاوتی برای بایاس دارند؛ بنابراین شکل واقعی tensorها در فریم‌ورک باید بررسی شود.

### 7.7 GRU | واحد بازگشتی دروازه‌دار

A common GRU implementation has three gates. With one bias vector per gate:

در پیاده‌سازی رایج GRU سه دروازه وجود دارد. با یک بردار بایاس برای هر دروازه:

\[
\boxed{P=3(DH+H^2+H)}
\]

In Keras, the common default `reset_after=True` implementation uses separate input and recurrent bias vectors, giving:

در پیاده‌سازی پیش‌فرض رایج Keras با `reset_after=True`، بایاس ورودی و بازگشتی جداگانه‌اند؛ بنابراین:

\[
P=3(DH+H^2+2H)
\]

Other implementations or settings may use one bias vector per gate. For exact counts, inspect the layer's actual weight shapes.

در پیاده‌سازی‌ها یا تنظیمات دیگر ممکن است برای هر دروازه فقط یک بردار بایاس وجود داشته باشد. برای شمارش دقیق، شکل وزن‌های واقعی لایه را بررسی کنید.

### 7.8 Dropout, ReLU, Softmax, and pooling | دراپ‌اوت، ReLU، Softmax و pooling

Standard Dropout, ReLU, Softmax, and pooling layers have **zero trainable parameters** in their usual forms.

لایه‌های استاندارد Dropout، ReLU، Softmax و pooling در شکل معمول خود **پارامتر قابل‌آموزش ندارند**.

Their configuration values, such as dropout rate or pooling size, are hyperparameters or layer settings, not trainable weights.

مقادیر تنظیمی آن‌ها مانند نرخ Dropout یا اندازه pooling، ابرپارامتر یا تنظیم لایه هستند و وزن قابل‌آموزش محسوب نمی‌شوند.

---

## 8. How to count parameters in practice | روش عملی شمارش پارامترها

### 8.1 Manual calculation | محاسبه دستی

1. Write down the shape of every layer.
2. Identify each layer's trainable tensors.
3. Identify its non-trainable tensors.
4. Calculate the number of elements in each tensor by multiplying its dimensions.
5. Sum trainable and non-trainable values separately.

۱. شکل و ابعاد تمام لایه‌ها را بنویسید.
۲. tensorهای قابل‌آموزش هر لایه را مشخص کنید.
۳. tensorهای غیرقابل‌آموزش را جدا کنید.
۴. تعداد عناصر هر tensor را با ضرب ابعاد آن محاسبه کنید.
۵. مجموع قابل‌آموزش و غیرقابل‌آموزش را جداگانه گزارش کنید.

### 8.2 Keras inspection | بررسی با Keras

```python
import numpy as np

# Print the standard Keras model summary
model.summary()

# Count trainable and non-trainable model variables
trainable_count = sum(
    int(np.prod(weight.shape))
    for weight in model.trainable_weights
)

non_trainable_count = sum(
    int(np.prod(weight.shape))
    for weight in model.non_trainable_weights
)

print("Trainable parameters:", trainable_count)
print("Non-trainable parameters:", non_trainable_count)
print("Total model parameters:", model.count_params())

# Inspect every variable and its shape
for variable in model.weights:
    print(
        variable.name,
        tuple(variable.shape),
        "trainable =", variable.trainable
    )
```

`model.count_params()` reports the model's parameter variables, including non-trainable model variables. `model.trainable_weights` and `model.non_trainable_weights` separate the two categories.

تابع `model.count_params()` تعداد متغیرهای پارامتری مدل را گزارش می‌کند و متغیرهای غیرقابل‌آموزش مدل را نیز در مجموع لحاظ می‌کند. دو فهرست `trainable_weights` و `non_trainable_weights` این دسته‌ها را جدا می‌کنند.

### 8.3 Inspect optimizer state | بررسی وضعیت بهینه‌ساز

After compiling and building/training the model, optimizer variables can be inspected. Exact APIs can vary by TensorFlow/Keras version.

پس از compile و ایجاد متغیرهای بهینه‌ساز، می‌توان وضعیت داخلی آن را بررسی کرد. API دقیق ممکن است با نسخه TensorFlow/Keras متفاوت باشد.

```python
# Depending on the Keras/TensorFlow version:
optimizer_variables = model.optimizer.variables

optimizer_state_count = sum(
    int(np.prod(variable.shape))
    for variable in optimizer_variables
)

print("Optimizer state variables:")
for variable in optimizer_variables:
    print(variable.name, tuple(variable.shape))

print("Total optimizer-state values:", optimizer_state_count)
```

Do not add optimizer-state values to `model.count_params()`. Report them separately.

مقادیر وضعیت بهینه‌ساز را به `model.count_params()` اضافه نکنید؛ آن‌ها را جداگانه گزارش کنید.

### 8.4 Count hyperparameters | شمارش ابرپارامترها

There is no tensor-element formula for hyperparameters. Instead, list the independent settings being selected or tuned.

برای ابرپارامترها فرمول شمارش تعداد عناصر tensor وجود ندارد. باید تنظیمات مستقل انتخاب‌شده یا مورد جست‌وجو را فهرست کرد.

Example configuration:
- Number of hidden layers: 2
- Hidden widths: 128 and 64
- Learning rate: 0.001
- Batch size: 100
- Epochs: 10
- Dropout rate: 0.2

In this example, six configuration choices are reported. If the width of each layer is treated as a separate variable, the two widths count as two hyperparameters.

در این مثال شش انتخاب پیکربندی گزارش شده است. اگر عرض هر لایه یک متغیر مستقل در نظر گرفته شود، عرض دو لایه دو ابرپارامتر جداگانه محسوب می‌شود.

### 8.5 Count FLOPs/MACs and memory | محاسبه FLOPs/MACs و حافظه

FLOPs and MACs depend on the operations performed for a specified input shape. They cannot be derived from parameter count alone. Use a profiler or framework-specific analysis tool and report:
- input shape and batch size;
- whether one MAC is counted as one or two FLOPs;
- inference or training mode;
- precision (FP32, FP16, INT8);
- framework and tool version.

FLOPs و MACs به عملیات انجام‌شده برای شکل ورودی مشخص وابسته‌اند و فقط از روی تعداد پارامترها قابل محاسبه نیستند. هنگام گزارش، شکل ورودی، batch size، تعریف FLOP، حالت inference یا training، دقت عددی و نسخه ابزار را مشخص کنید.

---

## 9. Optimizer-state example | مثال وضعیت بهینه‌ساز

Suppose a model has \(N=100,000\) trainable parameters.

فرض کنیم یک مدل \(N=100,000\) پارامتر قابل‌آموزش داشته باشد.

| Quantity | Approximate number of values | توضیح |
|---|---:|---|
| Model trainable parameters | 100,000 | وزن‌ها و بایاس‌های قابل‌آموزش |
| SGD momentum state | 100,000 | یک مقدار مومنتوم برای هر پارامتر |
| Adam first moment (m) | 100,000 | تخمین گشتاور اول |
| Adam second moment (v) | 100,000 | تخمین گشتاور دوم |
| Adam state total | 200,000 + small scalars | دو مقدار برای هر پارامتر، به‌علاوه شمارنده‌ها |

This table is an explanatory estimate, not a guarantee for every optimizer implementation.

این جدول یک تخمین آموزشی است و برای تمام پیاده‌سازی‌های بهینه‌ساز تضمین نمی‌شود.

---

## 10. Architecture width and parameter growth | تأثیر عرض شبکه بر تعداد پارامترها

For one hidden layer with input size \(I\), hidden width \(H\), and output size \(O\):

برای یک لایه پنهان با ورودی \(I\)، عرض پنهان \(H\) و خروجی \(O\):

\[
\boxed{P=(I+1)H+(H+1)O}
\]

When \(I\) and \(O\) are fixed, the parameter count increases linearly with \(H\).

وقتی اندازه ورودی و خروجی ثابت باشد، تعداد پارامترها با افزایش \(H\) به‌صورت خطی افزایش می‌یابد.

![Parameter count versus hidden width](figures/parameter_count_vs_width.png)

*Figure 3. Parameter count as hidden-layer width increases, for fixed input size 784 and output size 10. Original explanatory plot. شکل ۳. افزایش تعداد پارامترها با افزایش نورون‌های لایه پنهان، با ورودی ۷۸۴ و خروجی ۱۰.*

A larger parameter count can increase representational capacity, but it does not guarantee better test accuracy. Model selection should use validation data and reserve the test set for final evaluation [R1, R2, R3, R5, R8, R9, R10].

تعداد پارامتر بیشتر ممکن است ظرفیت بازنمایی مدل را افزایش دهد، اما تضمین‌کننده دقت بهتر روی داده تست نیست. انتخاب مدل باید با داده اعتبارسنجی انجام شود و داده تست برای ارزیابی نهایی کنار گذاشته شود [R1, R2, R3, R5, R8, R9, R10].

---

## 11. Selecting an appropriate architecture | انتخاب معماری مناسب

Recent reviews discuss systematic architecture search, automated machine learning, hyperparameter optimization, and model compression [R1–R10].

مرورهای جدید روش‌های جست‌وجوی معماری، یادگیری ماشین خودکار، بهینه‌سازی ابرپارامتر و فشرده‌سازی مدل را بررسی کرده‌اند [R1–R10].

Common approaches:
1. Manual comparison of candidate architectures.
2. Validation-based selection.
3. Grid search.
4. Random search.
5. Bayesian optimization.
6. Neural Architecture Search (NAS).
7. Regularization (L1/L2).
8. Pruning and compression.

روش‌های رایج:
۱. مقایسه دستی معماری‌های پیشنهادی؛
۲. انتخاب بر اساس عملکرد اعتبارسنجی؛
۳. جست‌وجوی شبکه‌ای؛
۴. جست‌وجوی تصادفی؛
۵. بهینه‌سازی بیزی؛
۶. جست‌وجوی معماری شبکه عصبی (NAS)؛
۷. منظم‌سازی L1/L2؛
۸. هرس و فشرده‌سازی مدل.

NAS reviews commonly organize the process around a search space, a search strategy, and an evaluation/validation strategy [R1, R2, R5, R8, R9]. Hyperparameter optimization reviews compare random, bandit-, model-, population-, and gradient-based approaches [R3, R10]. Compression and pruning reviews discuss how redundant weights or units may be removed to reduce model size or computation [R4, R6, R7].

مرورهای NAS معمولاً فرایند را بر اساس فضای جست‌وجو، راهبرد جست‌وجو و راهبرد ارزیابی/اعتبارسنجی دسته‌بندی می‌کنند [R1, R2, R5, R8, R9]. مرورهای بهینه‌سازی ابرپارامتر روش‌های تصادفی، مبتنی بر bandit، مبتنی بر مدل، جمعیتی و گرادیانی را مقایسه می‌کنند [R3, R10]. مرورهای فشرده‌سازی و هرس نیز روش‌های حذف وزن‌ها یا واحدهای کم‌اهمیت برای کاهش اندازه یا هزینه محاسباتی مدل را بررسی می‌کنند [R4, R6, R7].

### 11.1 Pruning and compression | هرس و فشرده‌سازی

- **Unstructured pruning:** removes individual weights/connections. It may create sparse tensors, but does not necessarily reduce the dense tensor dimensions or improve speed without sparse-kernel support.
- **Structured pruning:** removes complete neurons, channels, or groups of connections and can reduce the dimensions of subsequent layers.
- **Quantization:** represents weights/activations with fewer bits; it reduces storage per value but does not necessarily reduce the number of parameter entries.
- **Low-rank decomposition:** approximates a large matrix using smaller factor matrices; it can reduce the number of stored values.
- **Knowledge distillation:** trains a smaller student model to reproduce the behavior of a larger teacher; the student architecture may have fewer parameters.

- **هرس بدون ساختار:** وزن‌ها یا اتصال‌های منفرد را حذف می‌کند. ممکن است tensor تنک ایجاد کند، اما بدون پشتیبانی سخت‌افزاری از محاسبات تنک الزاماً ابعاد tensor یا زمان اجرا را کاهش نمی‌دهد.
- **هرس ساختاریافته:** نورون‌ها، کانال‌ها یا گروهی از اتصال‌ها را حذف می‌کند و می‌تواند ابعاد لایه‌های بعدی را کاهش دهد.
- **کوانتیزه‌سازی:** وزن‌ها یا فعال‌سازی‌ها را با بیت‌های کمتری نمایش می‌دهد؛ حافظه هر مقدار را کاهش می‌دهد، اما لزوماً تعداد مقادیر پارامتری را کم نمی‌کند.
- **تجزیه کم‌رتبه:** یک ماتریس بزرگ را با چند ماتریس کوچک‌تر تقریب می‌زند و می‌تواند تعداد مقادیر ذخیره‌شده را کاهش دهد.
- **تقطیر دانش:** یک مدل کوچک‌تر (دانش‌آموز) را برای تقلید رفتار مدل بزرگ‌تر (معلم) آموزش می‌دهد؛ معماری دانش‌آموز ممکن است پارامترهای کمتری داشته باشد.

The following figures are taken from an open-access review article by Liu et al. (2025), published under a Creative Commons Attribution (CC BY) license. The images are linked directly to the publisher's figure files; retain the article citation when reusing them [R4].

شکل‌های زیر از مقاله مروری Liu و همکاران (۲۰۲۵) گرفته شده‌اند که تحت مجوز دسترسی آزاد Creative Commons Attribution (CC BY) منتشر شده است. تصاویر از فایل‌های رسمی شکل در وب‌سایت ناشر نمایش داده می‌شوند؛ هنگام استفاده، ارجاع مقاله باید حفظ شود [R4].

![Model compression taxonomy, Liu et al. 2025, Figure 1](https://www.frontiersin.org/files/Articles/1518965/xml-images/frobt-12-1518965-g001.webp)

*Figure 4. Model-compression taxonomy. Reproduced from Liu et al. (2025), Figure 1, under CC BY 4.0. شکل ۴. طبقه‌بندی روش‌های فشرده‌سازی مدل؛ بازنشر از شکل ۱ مقاله Liu و همکاران (۲۰۲۵) با مجوز CC BY 4.0.*

![Network before and after pruning, Liu et al. 2025, Figure 4](https://www.frontiersin.org/files/Articles/1518965/xml-images/frobt-12-1518965-g004.webp)

*Figure 5. Illustration of weight pruning and neuron pruning. Reproduced from Liu et al. (2025), Figure 4, under CC BY 4.0. شکل ۵. نمایش هرس وزن و هرس نورون؛ بازنشر از شکل ۴ مقاله Liu و همکاران (۲۰۲۵) با مجوز CC BY 4.0.*

---

## 12. Ten recent review and survey papers (2024–2025) | ده مقاله مروری جدید

**Scope note | توضیح دامنه:** These papers do not all derive the elementary Dense-layer formula. They are included because they review architecture search, hyperparameter optimization, pruning, compression, or model efficiency—topics relevant to selecting and managing the number of parameters. The Dense formula in this assignment is derived directly from the dimensions of the layer's weight matrix and bias vector.

این مقاله‌ها همگی فرمول ساده شمارش پارامترهای Dense را استخراج نمی‌کنند. دلیل انتخاب آن‌ها این است که جست‌وجوی معماری، بهینه‌سازی ابرپارامتر، هرس، فشرده‌سازی و کارایی مدل را بررسی می‌کنند؛ موضوعاتی که به انتخاب و مدیریت تعداد پارامترها مرتبط‌اند. فرمول Dense در این تمرین مستقیماً از ابعاد ماتریس وزن و بردار بایاس به دست آمده است.

### [R1] Systematic review on neural architecture search (2025)

Salmani Pour Avval, S., Eskue, N. D., Groves, R. M., & Yaghoubi, V. (2025). *Systematic review on neural architecture search*. **Artificial Intelligence Review, 58**, 73.  
DOI: https://doi.org/10.1007/s10462-024-11058-w  
Full text / PDF: https://pure.tudelft.nl/ws/portalfiles/portal/234808447/s10462-024-11058-w.pdf

**Relevance:** Search space, search strategy, and validation strategy for architecture selection.  
**ارتباط:** فضای جست‌وجو، راهبرد جست‌وجو و راهبرد اعتبارسنجی برای انتخاب معماری.

### [R2] Advances in neural architecture search (2024)

Wang, X., & Zhu, W. (2024). *Advances in neural architecture search*. **National Science Review, 11**(8), nwae282.  
DOI: https://doi.org/10.1093/nsr/nwae282  
Full text: https://doi.org/10.1093/nsr/nwae282

**Relevance:** Systematic exploration of neural architecture configurations.  
**ارتباط:** بررسی نظام‌مند پیکربندی‌های مختلف معماری شبکه عصبی.

### [R3] Hyperparameter optimization in machine learning (2025)

Franceschi, L., Donini, M., Perrone, V., Klein, A., Archambeau, C., Seeger, M., Pontil, M., & Frasconi, P. (2025). *Hyperparameter optimization in machine learning*. **Foundations and Trends in Machine Learning, 18**(6), 975–1109.  
DOI: https://doi.org/10.1561/2200000088  
Preprint: https://arxiv.org/abs/2410.22854

**Relevance:** Random, bandit-, model-, population-, and gradient-based hyperparameter optimization.  
**ارتباط:** روش‌های تصادفی، مبتنی بر bandit، مدل، جمعیت و گرادیان برای تنظیم ابرپارامترها.

### [R4] A survey of model compression techniques: past, present, and future (2025)

Liu, D., Zhu, Y., Liu, Z., Liu, Y., Han, C., Tian, J., Li, R., & Yi, W. (2025). *A survey of model compression techniques: past, present, and future*. **Frontiers in Robotics and AI, 12**, 1518965.  
DOI: https://doi.org/10.3389/frobt.2025.1518965  
Full text: https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2025.1518965/full

**Relevance:** Pruning, quantization, low-rank decomposition, and knowledge distillation.  
**ارتباط:** هرس، کوانتیزه‌سازی، تجزیه کم‌رتبه و تقطیر دانش.

### [R5] A comprehensive review of network pruning based on pruning granularity and pruning time perspectives (2025)

Zhu, K., Hu, F., Ding, Y., Zhou, W., & Wang, R. (2025). *A comprehensive review of network pruning based on pruning granularity and pruning time perspectives*. **Neurocomputing, 626**, 129382.  
DOI: https://doi.org/10.1016/j.neucom.2025.129382

**Relevance:** Pruning granularity and when pruning is applied during model development.  
**ارتباط:** سطح حذف پارامترها و زمان انجام هرس در چرخه توسعه مدل.

### [R6] A survey on deep neural network pruning: taxonomy, comparison, analysis, and recommendations (2024)

Cheng, H., Zhang, M., & Shi, J. Q. (2024). *A survey on deep neural network pruning: taxonomy, comparison, analysis, and recommendations*. **IEEE Transactions on Pattern Analysis and Machine Intelligence, 46**(12), 10558–10578.  
DOI: https://doi.org/10.1109/TPAMI.2024.3447085  
PubMed: https://pubmed.ncbi.nlm.nih.gov/39167504/

**Relevance:** Taxonomy and comparison of deep-network pruning approaches.  
**ارتباط:** طبقه‌بندی و مقایسه روش‌های هرس شبکه‌های عمیق.

### [R7] A comprehensive review of model compression techniques in machine learning (2024)

Dantas, P. V., da Silva Jr., W. S., Cordeiro, L. C., et al. (2024). *A comprehensive review of model compression techniques in machine learning*. **Applied Intelligence, 54**, 11804–11844.  
DOI: https://doi.org/10.1007/s10489-024-05747-w

**Relevance:** Model compression methods and their impact on storage and computational cost.  
**ارتباط:** روش‌های فشرده‌سازی مدل و تأثیر آن‌ها بر حافظه و هزینه محاسباتی.

### [R8] Neural architecture search: A contemporary literature review for computer vision applications (2024)

Poyser, M., & Breckon, T. P. (2024). *Neural architecture search: A contemporary literature review for computer vision applications*. **Pattern Recognition, 147**, 110052.  
DOI: https://doi.org/10.1016/j.patcog.2023.110052  
Open-access repository: https://durham-repository.worktribe.com/output/1874778/neural-architecture-search-a-contemporary-literature-review-for-computer-vision-applications

**Relevance:** Contemporary NAS methods and their computational trade-offs.  
**ارتباط:** روش‌های جدید NAS و مصالحه‌های محاسباتی آن‌ها.

### [R9] Training-free neural architecture search: A review (2024)

Wu, M.-T., & Tsai, C.-W. (2024). *Training-free neural architecture search: A review*. **ICT Express, 10**(1), 213–231.  
DOI: https://doi.org/10.1016/j.icte.2023.11.001

**Relevance:** Training-free/zero-shot approaches for estimating candidate architectures with reduced search cost.  
**ارتباط:** روش‌های بدون آموزش یا zero-shot برای ارزیابی معماری‌های پیشنهادی با هزینه جست‌وجوی کمتر.

### [R10] Automated machine learning: past, present and future (2024)

Baratchi, M., Wang, C., Limmer, S., van Rijn, J. N., Hoos, H., Bäck, T., & Olhofer, M. (2024). *Automated machine learning: past, present and future*. **Artificial Intelligence Review, 57**, 122.  
DOI: https://doi.org/10.1007/s10462-024-10726-1  
Open-access PDF: https://publications.rwth-aachen.de/record/985693/files/985693.pdf

**Relevance:** AutoML, hyperparameter optimization, and neural architecture search.  
**ارتباط:** یادگیری ماشین خودکار، تنظیم ابرپارامتر و جست‌وجوی معماری شبکه عصبی.

---

## 13. Conclusion | نتیجه‌گیری

**English.** In a fully connected MLP, the number of trainable parameters in a Dense layer is determined by the number of input connections and output biases:

\[
P_l=(n_{l-1}+1)n_l
\]

For a complete MLP, the values are summed across Dense layers. Other layers require formulas based on their own tensor shapes. Trainable model parameters, non-trainable model variables, optimizer states, hyperparameters, and performance measures must be reported separately.

A larger model does not automatically generalize better. Architecture selection should balance validation performance, model complexity, memory, and computational cost.

**فارسی.** در یک MLP تمام‌متصل، تعداد پارامترهای قابل‌آموزش هر لایه Dense از تعداد اتصال‌های ورودی و بایاس‌های نورون‌های خروجی به دست می‌آید:

\[
P_l=(n_{l-1}+1)n_l
\]

برای کل شبکه، تعداد پارامترهای لایه‌های Dense با یکدیگر جمع می‌شود. برای سایر لایه‌ها باید از فرمول متناسب با شکل tensorهای همان لایه استفاده کرد. پارامترهای قابل‌آموزش، متغیرهای غیرقابل‌آموزش مدل، وضعیت بهینه‌ساز، ابرپارامترها و معیارهای عملکرد باید جداگانه گزارش شوند.

بزرگ‌تر بودن مدل لزوماً به تعمیم‌پذیری بهتر منجر نمی‌شود. انتخاب معماری باید میان عملکرد اعتبارسنجی، پیچیدگی مدل، حافظه و هزینه محاسباتی تعادل برقرار کند.

---

## 14. References and technical documentation | منابع و مستندات فنی

The ten review papers are listed in Section 12 with DOI and full-text links where available.

ده مقاله مروری در بخش ۱۲ همراه با DOI و لینک متن کامل در صورت دسترسی فهرست شده‌اند.

Additional technical documentation used for parameter definitions and framework-specific counting:

- Keras: Transfer learning and trainable/non-trainable weights: https://keras.io/guides/transfer_learning/
- Keras: BatchNormalization layer: https://keras.io/api/layers/normalization_layers/batch_normalization/
- TensorFlow: `tf.keras.layers.BatchNormalization`: https://www.tensorflow.org/api_docs/python/tf/keras/layers/BatchNormalization

---

## Figure and reuse notes | توضیحات شکل‌ها و حقوق استفاده

- Figures 1–3 are original explanatory diagrams created for this assignment.
- Figure 4 is an original summary diagram created for this assignment.
- Figures 4–5 in Section 11 are reproduced from Liu et al. (2025), *Frontiers in Robotics and AI*, under the article's CC BY 4.0 license. The original source and figure numbers are stated in their captions.
- Always retain the cited paper, figure number, and license information when reusing published figures.

- شکل‌های ۱ تا ۴ نمودارهای آموزشی هستند که برای این تمرین طراحی شده‌اند.
- شکل‌های ۴ و ۵ در بخش ۱۱ از مقاله Liu و همکاران (۲۰۲۵) در مجله Frontiers in Robotics and AI بازنشر شده‌اند و مقاله تحت مجوز CC BY 4.0 منتشر شده است. منبع اصلی و شماره شکل در زیرنویس تصاویر ذکر شده است.
- هنگام استفاده مجدد از شکل‌های منتشرشده، ارجاع مقاله، شماره شکل و اطلاعات مجوز را حفظ کنید.
