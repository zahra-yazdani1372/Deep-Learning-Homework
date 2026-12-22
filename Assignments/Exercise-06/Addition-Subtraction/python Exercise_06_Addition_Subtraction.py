
######################
# 01. Import Libraries
######################

import os
import csv
import time
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau
)


######################
# 02. Project Settings
######################

# مسیر اصلی تمرین 6
PROJECT_PATH = r"G:\Deep-Learning-Practice\Exercise-06"

# مسیر ذخیره مدل‌ها
MODEL_PATH = os.path.join(PROJECT_PATH, "models")

# مسیر ذخیره نمودارها
PLOT_PATH = os.path.join(PROJECT_PATH, "plots")

# مسیر ذخیره نتایج
RESULT_PATH = os.path.join(PROJECT_PATH, "results")

# ایجاد پوشه‌ها
for folder in [MODEL_PATH, PLOT_PATH, RESULT_PATH]:
    os.makedirs(folder, exist_ok=True)

# تعداد نمونه‌های دیتاست
NUM_TRAIN = 30000
NUM_VALIDATION = 3000
NUM_TEST = 3000

# تنظیمات آموزش
EPOCHS = 30
BATCH_SIZE = 128

# مقداردهی اولیه تصادفی
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

print("TensorFlow version:", tf.__version__)
print("Project path:", PROJECT_PATH)


######################
# 03. Character Vocabulary
######################

# کاراکترهای مورد استفاده در جمع و تفریق
CHARACTERS = "0123456789+-"

NUM_CHARACTERS = len(CHARACTERS)

# تبدیل کاراکتر به شماره
CHAR_TO_INDEX = {
    char: index
    for index, char in enumerate(CHARACTERS)
}

# تبدیل شماره به کاراکتر
INDEX_TO_CHAR = {
    index: char
    for index, char in enumerate(CHARACTERS)
}

print("Vocabulary:", CHARACTERS)
print("Number of characters:", NUM_CHARACTERS)


######################
# 04. Generate Arithmetic Results
######################

def calculate_output(a, b, operation):

    if operation == "addition":

        # جمع دو عدد سه رقمی
        result = a + b

        # خروجی چهار کاراکتری
        return f"{result:04d}"

    elif operation == "subtraction":

        # تفریق دو عدد سه رقمی
        result = a - b

        # در صورت منفی بودن جواب
        if result < 0:
            return f"-{abs(result):03d}"

        # در صورت مثبت یا صفر بودن جواب
        return f"{result:04d}"


######################
# 05. One-Hot Encoding
######################

def encode_text(text, max_length):

    # ایجاد ماتریس صفر
    encoded = np.zeros(
        (max_length, NUM_CHARACTERS),
        dtype=np.float32
    )

    # تبدیل هر کاراکتر به بردار One-Hot
    for position, char in enumerate(text):

        encoded[position, CHAR_TO_INDEX[char]] = 1.0

    return encoded


######################
# 06. Generate Dataset
######################

def generate_dataset(operation, number_of_samples, seed):

    rng = np.random.default_rng(seed)

    # تولید اعداد تصادفی سه رقمی
    a = rng.integers(
        100,
        1000,
        size=number_of_samples
    )

    b = rng.integers(
        100,
        1000,
        size=number_of_samples
    )

    input_texts = []
    output_texts = []

    # انتخاب علامت عملیات
    operator = "+" if operation == "addition" else "-"

    for i in range(number_of_samples):

        # ساخت ورودی هفت کاراکتری
        expression = (
            f"{a[i]:03d}{operator}{b[i]:03d}"
        )

        # محاسبه جواب
        answer = calculate_output(
            int(a[i]),
            int(b[i]),
            operation
        )

        input_texts.append(expression)
        output_texts.append(answer)

    # تبدیل ورودی‌ها به One-Hot
    X = np.array([
        encode_text(text, 7)
        for text in input_texts
    ])

    # تبدیل خروجی‌ها به One-Hot
    Y = np.array([
        encode_text(text, 4)
        for text in output_texts
    ])

    return X, Y, input_texts, output_texts


######################
# 07. Prepare Train, Validation and Test Data
######################

def prepare_data(operation):

    print("\nGenerating dataset:", operation)

    total_samples = (
        NUM_TRAIN +
        NUM_VALIDATION +
        NUM_TEST
    )

    # تولید دیتاست مستقل برای هر عملیات
    seed = (
        RANDOM_SEED
        if operation == "addition"
        else RANDOM_SEED + 1
    )

    X, Y, input_texts, output_texts = generate_dataset(
        operation,
        total_samples,
        seed
    )

    # تصادفی کردن ترتیب نمونه‌ها
    rng = np.random.default_rng(seed + 100)

    indices = rng.permutation(total_samples)

    X = X[indices]
    Y = Y[indices]

    # مرز داده‌های آموزشی
    train_end = NUM_TRAIN

    # مرز داده‌های اعتبارسنجی
    validation_end = NUM_TRAIN + NUM_VALIDATION

    # جداسازی داده‌ها
    X_train = X[:train_end]
    Y_train = Y[:train_end]

    X_validation = X[train_end:validation_end]
    Y_validation = Y[train_end:validation_end]

    X_test = X[validation_end:]
    Y_test = Y[validation_end:]

    print("Training shapes:", X_train.shape, Y_train.shape)
    print("Validation shapes:", X_validation.shape, Y_validation.shape)
    print("Test shapes:", X_test.shape, Y_test.shape)

    return (
        X_train, Y_train,
        X_validation, Y_validation,
        X_test, Y_test
    )


######################
# 08. CNN Architecture
######################

def build_cnn_model():

    model = keras.Sequential([

        layers.Input(
            shape=(7, NUM_CHARACTERS)
        ),

        # کانولوشن یک بعدی برای استخراج الگوهای کاراکتری
        layers.Conv1D(
            filters=64,
            kernel_size=3,
            padding="same",
            activation="relu"
        ),

        # لایه کانولوشن دوم
        layers.Conv1D(
            filters=128,
            kernel_size=3,
            padding="same",
            activation="relu"
        ),

        # تبدیل ویژگی‌ها به بردار
        layers.Flatten(),

        # لایه تمام متصل
        layers.Dense(
            256,
            activation="relu"
        ),

        # تولید 48 مقدار برای 4 کاراکتر خروجی
        layers.Dense(
            4 * NUM_CHARACTERS
        ),

        # تبدیل به شکل خروجی
        layers.Reshape(
            (4, NUM_CHARACTERS)
        ),

        # محاسبه احتمال هر کاراکتر
        layers.Softmax(axis=-1)

    ])

    return model


######################
# 09. RNN Architecture
######################

def build_rnn_model():

    model = keras.Sequential([

        layers.Input(
            shape=(7, NUM_CHARACTERS)
        ),

        # پردازش ترتیبی ورودی
        layers.SimpleRNN(
            128,
            return_sequences=True
        ),

        # تبدیل خروجی‌های زمانی به بردار
        layers.Flatten(),

        layers.Dense(
            256,
            activation="relu"
        ),

        layers.Dense(
            4 * NUM_CHARACTERS
        ),

        layers.Reshape(
            (4, NUM_CHARACTERS)
        ),

        layers.Softmax(axis=-1)

    ])

    return model


######################
# 10. GRU Architecture
######################

def build_gru_model():

    model = keras.Sequential([

        layers.Input(
            shape=(7, NUM_CHARACTERS)
        ),

        # پردازش ترتیبی با واحد GRU
        layers.GRU(
            128,
            return_sequences=True
        ),

        layers.Flatten(),

        layers.Dense(
            256,
            activation="relu"
        ),

        layers.Dense(
            4 * NUM_CHARACTERS
        ),

        layers.Reshape(
            (4, NUM_CHARACTERS)
        ),

        layers.Softmax(axis=-1)

    ])

    return model


######################
# 11. Decode Model Predictions
######################

def decode_predictions(predictions):

    # انتخاب کاراکتر دارای بیشترین احتمال
    predicted_indices = np.argmax(
        predictions,
        axis=-1
    )

    decoded_texts = []

    for sequence in predicted_indices:

        text = "".join(
            INDEX_TO_CHAR[index]
            for index in sequence
        )

        decoded_texts.append(text)

    return decoded_texts


######################
# 12. Calculate Exact Match Accuracy
######################

def calculate_exact_accuracy(
    model,
    X_test,
    Y_test
):

    predictions = model.predict(
        X_test,
        verbose=0
    )

    predicted_texts = decode_predictions(
        predictions
    )

    actual_texts = decode_predictions(
        Y_test
    )

    # مقایسه کامل رشته پیش‌بینی‌شده با جواب واقعی
    correct = sum(
        predicted == actual
        for predicted, actual in zip(
            predicted_texts,
            actual_texts
        )
    )

    exact_accuracy = correct / len(actual_texts)

    return (
        exact_accuracy,
        predicted_texts,
        actual_texts
    )


######################
# 13. Save Training Plots
######################

def save_training_plots(history, architecture, operation):

    folder = os.path.join(
        PLOT_PATH,
        architecture
    )

    os.makedirs(folder, exist_ok=True)

    # نمودار Accuracy
    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history["categorical_accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        history.history["val_categorical_accuracy"],
        label="Validation Accuracy"
    )

    plt.title(
        f"{architecture} - {operation} Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.savefig(
        os.path.join(
            folder,
            f"{operation}_Accuracy.png"
        ),
        dpi=300
    )

    plt.close()

    # نمودار Loss
    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history["loss"],
        label="Training Loss"
    )

    plt.plot(
        history.history["val_loss"],
        label="Validation Loss"
    )

    plt.title(
        f"{architecture} - {operation} Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.savefig(
        os.path.join(
            folder,
            f"{operation}_Loss.png"
        ),
        dpi=300
    )

    plt.close()


######################
# 14. Train and Evaluate Model
######################

def train_and_evaluate(
    architecture,
    operation,
    model_builder,
    data
):

    (
        X_train, Y_train,
        X_validation, Y_validation,
        X_test, Y_test
    ) = data

    print("\n" + "=" * 60)
    print(architecture, "-", operation)
    print("=" * 60)

    # ساخت مدل
    model = model_builder()

    # تنظیم مدل برای آموزش
    model.compile(

        optimizer=keras.optimizers.Adam(
            learning_rate=0.001
        ),

        loss="categorical_crossentropy",

        metrics=[
            "categorical_accuracy"
        ]
    )

    # نمایش معماری
    model.summary()

    # تنظیمات کنترل فرایند آموزش
    callbacks = [

        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=0.00001
        )

    ]

    # شروع زمان‌سنجی
    start_time = time.time()

    # آموزش مدل
    history = model.fit(

        X_train,
        Y_train,

        validation_data=(
            X_validation,
            Y_validation
        ),

        epochs=EPOCHS,
        batch_size=BATCH_SIZE,

        callbacks=callbacks,

        verbose=1
    )

    # محاسبه زمان آموزش
    training_time = time.time() - start_time

    # ارزیابی مدل
    test_loss, character_accuracy = model.evaluate(
        X_test,
        Y_test,
        verbose=0
    )

    # محاسبه دقت کل رشته
    (
        exact_accuracy,
        predictions,
        actuals
    ) = calculate_exact_accuracy(
        model,
        X_test,
        Y_test
    )

    print("\nEvaluation Results:")

    print("Test Loss:", test_loss)

    print(
        "Character Accuracy:",
        character_accuracy
    )

    print(
        "Exact Match Accuracy:",
        exact_accuracy
    )

    print(
        "Training Time:",
        round(training_time, 2),
        "seconds"
    )

    # ذخیره مدل
    model_folder = os.path.join(
        MODEL_PATH,
        architecture
    )

    os.makedirs(model_folder, exist_ok=True)

    model_name = (
        f"{architecture}_{operation}.keras"
    )

    model.save(
        os.path.join(
            model_folder,
            model_name
        )
    )

    print("Model saved:", model_name)

    # ذخیره نمودارها
    save_training_plots(
        history,
        architecture,
        operation
    )

    # نمایش نمونه پیش‌بینی‌ها
    print("\nSample Predictions:")

    for i in range(5):

        print(
            "Actual:",
            actuals[i],
            "| Predicted:",
            predictions[i],
            "| Correct:",
            actuals[i] == predictions[i]
        )

    return {

        "Architecture": architecture,

        "Operation": operation,

        "Test_Loss": float(test_loss),

        "Character_Accuracy": float(character_accuracy),

        "Exact_Match_Accuracy": float(exact_accuracy),

        "Training_Time_Seconds": float(training_time)

    }


######################
# 15. Define Architectures
######################

architectures = {

    "CNN": build_cnn_model,

    "RNN": build_rnn_model,

    "GRU": build_gru_model

}


######################
# 16. Run Addition and Subtraction Experiments
######################

operations = [

    "addition",

    "subtraction"

]

all_results = []

for operation in operations:

    # دیتاست مستقل هر عملیات
    data = prepare_data(operation)

    for architecture, model_builder in architectures.items():

        # آموزش مدل مستقل
        result = train_and_evaluate(

            architecture,

            operation,

            model_builder,

            data

        )

        all_results.append(result)


######################
# 17. Save Comparison Table
######################

csv_path = os.path.join(
    RESULT_PATH,
    "Addition_Subtraction_Comparison.csv"
)

with open(
    csv_path,
    mode="w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(

        file,

        fieldnames=[

            "Architecture",

            "Operation",

            "Test_Loss",

            "Character_Accuracy",

            "Exact_Match_Accuracy",

            "Training_Time_Seconds"

        ]

    )

    writer.writeheader()

    writer.writerows(all_results)


######################
# 18. Final Results
######################

print("\n" + "=" * 60)

print("FINAL COMPARISON: ADDITION AND SUBTRACTION")

print("=" * 60)

for result in all_results:

    print(

        result["Architecture"],

        "|",

        result["Operation"],

        "| Exact Accuracy:",

        round(
            result["Exact_Match_Accuracy"] * 100,
            2
        ),

        "%"

    )

print("\nAll experiments completed successfully.")

print("Models saved in:", MODEL_PATH)

print("Plots saved in:", PLOT_PATH)

print("Comparison file:", csv_path)
