
###################### 1. IMPORT LIBRARIES ######################

import os
import numpy as np
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers

import matplotlib.pyplot as plt


# تعیین Seed برای تکرارپذیری نتایج
np.random.seed(42)
tf.random.set_seed(42)


###################### 2. SET PARAMETERS ######################

# تعداد نمونه‌های آموزشی برای هر عملیات
TRAINING_SIZE = 50000

# تعداد نمونه‌های آزمایشی برای هر عملیات
TEST_SIZE = 5000

# طول ورودی: سه رقم + عملگر + سه رقم
INPUT_LENGTH = 7

# طول خروجی: چهار کاراکتر
OUTPUT_LENGTH = 4

# مجموعه کاراکترهای مجاز
CHARS = '0123456789+-'

# تعداد کل کاراکترها
NUM_CHARS = len(CHARS)

# مسیر پوشه تمرین
SAVE_DIR = r"G:\Deep-Learning-Practice\Exercise-05"

# ایجاد پوشه در صورت نیاز
os.makedirs(SAVE_DIR, exist_ok=True)

print("TensorFlow version:", tf.__version__)
print("Number of characters:", NUM_CHARS)
print("Save directory:", SAVE_DIR)


###################### 3. CHARACTER TABLE ######################

# تبدیل کاراکترها به نمایش One-Hot
# و تبدیل خروجی One-Hot به رشته

class CharacterTable:

    def __init__(self, chars):

        self.chars = sorted(set(chars))

        self.char_to_index = {
            char: index
            for index, char in enumerate(self.chars)
        }

        self.index_to_char = {
            index: char
            for index, char in enumerate(self.chars)
        }

    # تبدیل رشته به ماتریس One-Hot
    def encode(self, text):

        encoded = np.zeros(
            (len(text), len(self.chars)),
            dtype=np.float32
        )

        for position, char in enumerate(text):

            encoded[position, self.char_to_index[char]] = 1

        return encoded

    # تبدیل ماتریس One-Hot به رشته
    def decode(self, encoded):

        indices = np.argmax(encoded, axis=-1)

        return ''.join(
            self.index_to_char[index]
            for index in indices
        )


# ساخت جدول کاراکترها
ct = CharacterTable(CHARS)


###################### 4. GENERATE DATASET ######################

# تولید داده‌های مستقل برای جمع یا تفریق
# ورودی هر نمونه شامل 7 کاراکتر است.

def generate_dataset(operation, number_of_samples, used_questions, seed):

    rng = np.random.default_rng(seed)

    questions = []
    answers = []

    while len(questions) < number_of_samples:

        # تولید دو عدد سه‌رقمی
        a = int(rng.integers(100, 1000))
        b = int(rng.integers(100, 1000))

        # ساخت عبارت ریاضی
        question = f'{a}{operation}{b}'

        # جلوگیری از تکرار سوال
        if question in used_questions:
            continue

        used_questions.add(question)

        # محاسبه نتیجه جمع
        if operation == '+':

            result = a + b

            # خروجی چهارکاراکتری
            answer = f'{result:04d}'

        # محاسبه نتیجه تفریق
        elif operation == '-':

            result = a - b

            if result < 0:

                # علامت منفی به همراه سه رقم
                answer = '-' + f'{abs(result):03d}'

            else:

                # پاسخ مثبت چهارکاراکتری
                answer = f'{result:04d}'

        else:

            raise ValueError("Operation must be + or -")

        questions.append(question)
        answers.append(answer)

    return questions, answers


###################### 5. CREATE ADDITION DATASET ######################

# ساخت داده‌های آموزشی و آزمایشی جمع

used_addition = set()

addition_train_questions, addition_train_answers = generate_dataset(
    operation='+',
    number_of_samples=TRAINING_SIZE,
    used_questions=used_addition,
    seed=42
)

addition_test_questions, addition_test_answers = generate_dataset(
    operation='+',
    number_of_samples=TEST_SIZE,
    used_questions=used_addition,
    seed=43
)

print("\nADDITION DATASET")

print("Training samples:", len(addition_train_questions))
print("Testing samples:", len(addition_test_questions))

for i in range(5):

    print(
        addition_train_questions[i],
        "=",
        addition_train_answers[i]
    )


###################### 6. CREATE SUBTRACTION DATASET ######################

# ساخت داده‌های آموزشی و آزمایشی تفریق

used_subtraction = set()

subtraction_train_questions, subtraction_train_answers = generate_dataset(
    operation='-',
    number_of_samples=TRAINING_SIZE,
    used_questions=used_subtraction,
    seed=44
)

subtraction_test_questions, subtraction_test_answers = generate_dataset(
    operation='-',
    number_of_samples=TEST_SIZE,
    used_questions=used_subtraction,
    seed=45
)

print("\nSUBTRACTION DATASET")

print("Training samples:", len(subtraction_train_questions))
print("Testing samples:", len(subtraction_test_questions))

for i in range(5):

    print(
        subtraction_train_questions[i],
        "=",
        subtraction_train_answers[i]
    )


###################### 7. ONE-HOT ENCODING FUNCTION ######################

# تبدیل سوال‌ها و جواب‌ها به آرایه‌های One-Hot

def encode_dataset(questions, answers):

    X = np.zeros(
        (len(questions), INPUT_LENGTH, NUM_CHARS),
        dtype=np.float32
    )

    Y = np.zeros(
        (len(answers), OUTPUT_LENGTH, NUM_CHARS),
        dtype=np.float32
    )

    for i, question in enumerate(questions):

        X[i] = ct.encode(question)

    for i, answer in enumerate(answers):

        Y[i] = ct.encode(answer)

    return X, Y


###################### 8. ENCODE ADDITION DATA ######################

# تبدیل داده‌های جمع به One-Hot

X_add_train, Y_add_train = encode_dataset(
    addition_train_questions,
    addition_train_answers
)

X_add_test, Y_add_test = encode_dataset(
    addition_test_questions,
    addition_test_answers
)

print("\nADDITION DATA SHAPES")

print("X train:", X_add_train.shape)
print("Y train:", Y_add_train.shape)

print("X test:", X_add_test.shape)
print("Y test:", Y_add_test.shape)


###################### 9. ENCODE SUBTRACTION DATA ######################

# تبدیل داده‌های تفریق به One-Hot

X_sub_train, Y_sub_train = encode_dataset(
    subtraction_train_questions,
    subtraction_train_answers
)

X_sub_test, Y_sub_test = encode_dataset(
    subtraction_test_questions,
    subtraction_test_answers
)

print("\nSUBTRACTION DATA SHAPES")

print("X train:", X_sub_train.shape)
print("Y train:", Y_sub_train.shape)

print("X test:", X_sub_test.shape)
print("Y test:", Y_sub_test.shape)


###################### 10. BUILD MLP MODEL ######################

# ساخت معماری شبکه عصبی MLP

def build_mlp_model():

    model = keras.Sequential([

        # ورودی: 7 کاراکتر و 12 ویژگی برای هر کاراکتر
        layers.Input(shape=(INPUT_LENGTH, NUM_CHARS)),

        # تبدیل ورودی به بردار یک‌بعدی
        layers.Flatten(),

        # لایه مخفی اول
        layers.Dense(
            256,
            activation='relu'
        ),

        # لایه مخفی دوم
        layers.Dense(
            256,
            activation='relu'
        ),

        # تولید 48 مقدار خروجی
        layers.Dense(
            OUTPUT_LENGTH * NUM_CHARS
        ),

        # تبدیل خروجی به 4 موقعیت کاراکتری
        layers.Reshape(
            (OUTPUT_LENGTH, NUM_CHARS)
        ),

        # محاسبه احتمال هر کاراکتر
        layers.Softmax(axis=-1)

    ])

    # تنظیمات آموزش
    model.compile(

        optimizer=keras.optimizers.Adam(
            learning_rate=0.001
        ),

        loss='categorical_crossentropy',

        metrics=['accuracy']

    )

    return model


###################### 11. BUILD ADDITION MODEL ######################

# ساخت مدل مستقل برای جمع

model_addition = build_mlp_model()

model_addition.summary()


###################### 12. TRAIN ADDITION MODEL ######################

# توقف آموزش در صورت متوقف شدن بهبود اعتبارسنجی

early_stopping_add = keras.callbacks.EarlyStopping(

    monitor='val_loss',

    patience=7,

    restore_best_weights=True

)

# آموزش مدل جمع

history_addition = model_addition.fit(

    X_add_train,

    Y_add_train,

    batch_size=128,

    epochs=50,

    validation_split=0.1,

    callbacks=[early_stopping_add],

    verbose=1

)


###################### 13. BUILD SUBTRACTION MODEL ######################

# ساخت مدل مستقل برای تفریق

model_subtraction = build_mlp_model()

model_subtraction.summary()


###################### 14. TRAIN SUBTRACTION MODEL ######################

# توقف آموزش در صورت متوقف شدن بهبود اعتبارسنجی

early_stopping_sub = keras.callbacks.EarlyStopping(

    monitor='val_loss',

    patience=7,

    restore_best_weights=True

)

# آموزش مدل تفریق

history_subtraction = model_subtraction.fit(

    X_sub_train,

    Y_sub_train,

    batch_size=128,

    epochs=50,

    validation_split=0.1,

    callbacks=[early_stopping_sub],

    verbose=1

)


###################### 15. PLOT TRAINING ACCURACY ######################

# مقایسه دقت آموزش و اعتبارسنجی دو مدل

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.plot(
    history_addition.history['accuracy'],
    label='Training'
)

plt.plot(
    history_addition.history['val_accuracy'],
    label='Validation'
)

plt.title('Addition Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()


plt.subplot(1, 2, 2)

plt.plot(
    history_subtraction.history['accuracy'],
    label='Training'
)

plt.plot(
    history_subtraction.history['val_accuracy'],
    label='Validation'
)

plt.title('Subtraction Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.tight_layout()
plt.show()


###################### 16. PLOT TRAINING LOSS ######################

# مقایسه خطای آموزش و اعتبارسنجی

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.plot(
    history_addition.history['loss'],
    label='Training'
)

plt.plot(
    history_addition.history['val_loss'],
    label='Validation'
)

plt.title('Addition Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()


plt.subplot(1, 2, 2)

plt.plot(
    history_subtraction.history['loss'],
    label='Training'
)

plt.plot(
    history_subtraction.history['val_loss'],
    label='Validation'
)

plt.title('Subtraction Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()


###################### 17. EVALUATE ADDITION MODEL ######################

# ارزیابی مدل جمع با داده‌های آزمایشی

addition_loss, addition_accuracy = model_addition.evaluate(

    X_add_test,
    Y_add_test,
    verbose=0

)

print("\nADDITION EVALUATION")

print("Test Loss:", addition_loss)

print("Character Accuracy:", addition_accuracy)


###################### 18. EVALUATE SUBTRACTION MODEL ######################

# ارزیابی مدل تفریق با داده‌های آزمایشی

subtraction_loss, subtraction_accuracy = model_subtraction.evaluate(

    X_sub_test,
    Y_sub_test,
    verbose=0

)

print("\nSUBTRACTION EVALUATION")

print("Test Loss:", subtraction_loss)

print("Character Accuracy:", subtraction_accuracy)


###################### 19. EXACT MATCH ACCURACY ######################

# بررسی درستی تمام چهار کاراکتر پاسخ
# هر نمونه فقط زمانی درست است که هر چهار کاراکتر درست باشند.

def calculate_exact_accuracy(model, X_test, Y_test):

    predictions = model.predict(
        X_test,
        verbose=0
    )

    predicted_indices = np.argmax(
        predictions,
        axis=-1
    )

    true_indices = np.argmax(
        Y_test,
        axis=-1
    )

    correct_samples = np.all(
        predicted_indices == true_indices,
        axis=1
    )

    exact_accuracy = np.mean(correct_samples)

    return exact_accuracy


addition_exact_accuracy = calculate_exact_accuracy(
    model_addition,
    X_add_test,
    Y_add_test
)

subtraction_exact_accuracy = calculate_exact_accuracy(
    model_subtraction,
    X_sub_test,
    Y_sub_test
)

print("\nEXACT MATCH ACCURACY")

print("Addition:", addition_exact_accuracy)

print("Subtraction:", subtraction_exact_accuracy)


###################### 20. PREDICTION FUNCTION ######################

# دریافت عبارت ریاضی و پیش‌بینی پاسخ توسط مدل

def predict_calculation(question, model):

    if len(question) != INPUT_LENGTH:

        raise ValueError(
            "Input must contain exactly 7 characters."
        )

    encoded_question = ct.encode(question)

    # اضافه کردن بعد Batch
    encoded_question = np.expand_dims(
        encoded_question,
        axis=0
    )

    prediction = model.predict(
        encoded_question,
        verbose=0
    )

    # تبدیل خروجی مدل به رشته
    answer = ct.decode(prediction[0])

    return answer


###################### 21. TEST ADDITION PREDICTIONS ######################

# آزمایش مدل جمع با نمونه‌های جدید

addition_examples = [

    '125+234',
    '456+321',
    '999+999',
    '100+100',
    '567+123'

]

print("\nADDITION PREDICTIONS")

for question in addition_examples:

    prediction = predict_calculation(
        question,
        model_addition
    )

    actual = f'{int(question[:3]) + int(question[4:]):04d}'

    print(
        question,
        "| Predicted:",
        prediction,
        "| Actual:",
        actual
    )


###################### 22. TEST SUBTRACTION PREDICTIONS ######################

# آزمایش مدل تفریق
# شامل پاسخ مثبت، صفر و منفی

subtraction_examples = [

    '567-123',
    '900-100',
    '100-999',
    '500-500',
    '234-567'

]

print("\nSUBTRACTION PREDICTIONS")

for question in subtraction_examples:

    prediction = predict_calculation(
        question,
        model_subtraction
    )

    result = int(question[:3]) - int(question[4:])

    if result < 0:

        actual = '-' + f'{abs(result):03d}'

    else:

        actual = f'{result:04d}'

    print(
        question,
        "| Predicted:",
        prediction,
        "| Actual:",
        actual
    )


###################### 23. SAVE MODELS ######################

# ذخیره مدل‌ها در پوشه تمرین
# استفاده از مسیر کامل برای جلوگیری از خطای PermissionError

addition_path = os.path.join(
    SAVE_DIR,
    "Addition_MLP_Model.keras"
)

subtraction_path = os.path.join(
    SAVE_DIR,
    "Subtraction_MLP_Model.keras"
)

# ذخیره مدل جمع
model_addition.save(addition_path)

# ذخیره مدل تفریق
model_subtraction.save(subtraction_path)

print("\nMODELS SAVED SUCCESSFULLY")

print("Addition model:", addition_path)

print("Subtraction model:", subtraction_path)


###################### 24. LOAD SAVED MODELS ######################

# بارگذاری مجدد مدل‌های ذخیره‌شده
# برای اطمینان از اینکه فایل‌ها قابل استفاده هستند.

loaded_addition_model = keras.models.load_model(
    addition_path
)

loaded_subtraction_model = keras.models.load_model(
    subtraction_path
)

print("\nBOTH MODELS LOADED SUCCESSFULLY")


###################### 25. TEST LOADED MODELS ######################

# آزمایش مدل جمع پس از بارگذاری

print("\nTEST LOADED ADDITION MODEL")

print(
    "125+234 =",
    predict_calculation(
        '125+234',
        loaded_addition_model
    )
)

# آزمایش مدل تفریق پس از بارگذاری

print("\nTEST LOADED SUBTRACTION MODEL")

print(
    "100-999 =",
    predict_calculation(
        '100-999',
        loaded_subtraction_model
    )
)


###################### 26. FINAL RESULTS ######################

print("\n========== FINAL RESULTS ==========")

print("Addition Test Loss:", addition_loss)

print("Addition Character Accuracy:", addition_accuracy)

print("Addition Exact Match Accuracy:", addition_exact_accuracy)

print("-----------------------------------")

print("Subtraction Test Loss:", subtraction_loss)

print("Subtraction Character Accuracy:", subtraction_accuracy)

print("Subtraction Exact Match Accuracy:", subtraction_exact_accuracy)

print("-----------------------------------")

print("Addition Model Saved:", os.path.exists(addition_path))

print("Subtraction Model Saved:", os.path.exists(subtraction_path))

print("===================================")
