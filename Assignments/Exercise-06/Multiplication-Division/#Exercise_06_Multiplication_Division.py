#Exercise_06_Multiplication_Division
######################
# Exercise 06
# Multiplication and Division
# CNN, RNN and GRU
######################

import os
import csv
import time
import numpy as np
import matplotlib.pyplot as plt

from tensorflow import keras
from tensorflow.keras import layers

######################
# 1. Project Configuration
######################

PROJECT_PATH = r"G:\Deep-Learning-Practice\Exercise-06-Multiplication-Division"

MODELS_PATH = os.path.join(PROJECT_PATH, "models")
PLOTS_PATH = os.path.join(PROJECT_PATH, "plots")
RESULTS_PATH = os.path.join(PROJECT_PATH, "results")

for folder in [
    MODELS_PATH,
    PLOTS_PATH,
    RESULTS_PATH
]:
    os.makedirs(folder, exist_ok=True)

for architecture in ["CNN", "RNN", "GRU"]:
    os.makedirs(
        os.path.join(MODELS_PATH, architecture),
        exist_ok=True
    )

    os.makedirs(
        os.path.join(PLOTS_PATH, architecture),
        exist_ok=True
    )

RANDOM_SEED = 42

NUM_TRAIN = 30000
NUM_VALIDATION = 3000
NUM_TEST = 3000

EPOCHS = 30
BATCH_SIZE = 128

np.random.seed(RANDOM_SEED)
keras.utils.set_random_seed(RANDOM_SEED)

######################
# 2. Character Vocabulary
######################

CHARS = "0123456789*/"

CHAR_TO_INDEX = {
    char: index
    for index, char in enumerate(CHARS)
}

INDEX_TO_CHAR = {
    index: char
    for char, index in CHAR_TO_INDEX.items()
}

NUM_CHARS = len(CHARS)

INPUT_LENGTH = 7
OUTPUT_LENGTH = 6

######################
# 3. Generate Random Dataset
######################

def generate_dataset(operation, number_of_samples):

    # تولید دو عدد سه رقمی
    a = np.random.randint(
        100,
        1000,
        size=number_of_samples
    )

    b = np.random.randint(
        100,
        1000,
        size=number_of_samples
    )

    # تعیین علامت عملیات
    if operation == "multiplication":

        operator = "*"

        results = a * b

        targets = [
            f"{value:06d}"
            for value in results
        ]

    elif operation == "division":

        operator = "/"

        quotients = a // b
        remainders = a % b

        targets = [
            f"{q:03d}{r:03d}"
            for q, r in zip(quotients, remainders)
        ]

    else:

        raise ValueError("Unknown operation")

    # ساخت ورودی های هفت کاراکتری
    expressions = [
        f"{x:03d}{operator}{y:03d}"
        for x, y in zip(a, b)
    ]

    # تبدیل ورودی به آرایه One-Hot
    X = np.zeros(
        (number_of_samples, INPUT_LENGTH, NUM_CHARS),
        dtype=np.float32
    )

    for i, expression in enumerate(expressions):

        for j, char in enumerate(expression):

            X[i, j, CHAR_TO_INDEX[char]] = 1

    # تبدیل خروجی به آرایه One-Hot
    Y = np.zeros(
        (number_of_samples, OUTPUT_LENGTH, NUM_CHARS),
        dtype=np.float32
    )

    for i, target in enumerate(targets):

        for j, char in enumerate(target):

            Y[i, j, CHAR_TO_INDEX[char]] = 1

    return X, Y

######################
# 4. Build CNN Model
######################

def build_cnn_model():

    model = keras.Sequential([

        layers.Input(
            shape=(INPUT_LENGTH, NUM_CHARS)
        ),

        layers.Conv1D(
            filters=64,
            kernel_size=3,
            padding="same",
            activation="relu"
        ),

        layers.Conv1D(
            filters=128,
            kernel_size=3,
            padding="same",
            activation="relu"
        ),

        layers.Flatten(),

        layers.Dense(
            256,
            activation="relu"
        ),

        layers.Dense(
            OUTPUT_LENGTH * NUM_CHARS
        ),

        layers.Reshape(
            (OUTPUT_LENGTH, NUM_CHARS)
        ),

        layers.Softmax(axis=-1)

    ])

    return model

######################
# 5. Build RNN Model
######################

def build_rnn_model():

    model = keras.Sequential([

        layers.Input(
            shape=(INPUT_LENGTH, NUM_CHARS)
        ),

        layers.SimpleRNN(
            128,
            return_sequences=True
        ),

        layers.Flatten(),

        layers.Dense(
            256,
            activation="relu"
        ),

        layers.Dense(
            OUTPUT_LENGTH * NUM_CHARS
        ),

        layers.Reshape(
            (OUTPUT_LENGTH, NUM_CHARS)
        ),

        layers.Softmax(axis=-1)

    ])

    return model

######################
# 6. Build GRU Model
######################

def build_gru_model():

    model = keras.Sequential([

        layers.Input(
            shape=(INPUT_LENGTH, NUM_CHARS)
        ),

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
            OUTPUT_LENGTH * NUM_CHARS
        ),

        layers.Reshape(
            (OUTPUT_LENGTH, NUM_CHARS)
        ),

        layers.Softmax(axis=-1)

    ])

    return model

######################
# 7. Decode Predictions
######################

def decode_predictions(array):

    indices = np.argmax(
        array,
        axis=-1
    )

    decoded = []

    for row in indices:

        text = "".join(
            INDEX_TO_CHAR[index]
            for index in row
        )

        decoded.append(text)

    return decoded

######################
# 8. Calculate Exact Match
######################

def calculate_exact_accuracy(model, X_test, Y_test):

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

    correct = sum(
        p == a
        for p, a in zip(
            predicted_texts,
            actual_texts
        )
    )

    accuracy = correct / len(actual_texts)

    return accuracy

######################
# 9. Plot Training History
######################

def save_training_plots(history, architecture, operation):

    folder = os.path.join(
        PLOTS_PATH,
        architecture
    )

    # نمودار دقت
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
    plt.ylabel("Character Accuracy")

    plt.legend()
    plt.grid(True)

    plt.savefig(
        os.path.join(
            folder,
            f"{architecture}_{operation}_Accuracy.png"
        ),
        dpi=300,
        bbox_inches="tight"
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
            f"{architecture}_{operation}_Loss.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

######################
# 10. Train and Evaluate Model
######################

def train_and_evaluate(
    architecture,
    operation,
    X_train,
    Y_train,
    X_val,
    Y_val,
    X_test,
    Y_test
):

    print("\n" + "=" * 70)

    print(
        f"Training {architecture} - {operation}"
    )

    print("=" * 70)

    # انتخاب معماری
    if architecture == "CNN":

        model = build_cnn_model()

    elif architecture == "RNN":

        model = build_rnn_model()

    elif architecture == "GRU":

        model = build_gru_model()

    # کامپایل مدل
    model.compile(

        optimizer=keras.optimizers.Adam(
            learning_rate=0.001
        ),

        loss="categorical_crossentropy",

        metrics=[
            "categorical_accuracy"
        ]

    )

    model.summary()

    # توقف زودهنگام
    early_stopping = keras.callbacks.EarlyStopping(

        monitor="val_loss",

        patience=5,

        restore_best_weights=True

    )

    # کاهش نرخ یادگیری
    reduce_lr = keras.callbacks.ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.5,

        patience=3,

        min_lr=0.00001

    )

    # شروع زمان آموزش
    start_time = time.time()

    history = model.fit(

        X_train,
        Y_train,

        validation_data=(
            X_val,
            Y_val
        ),

        epochs=EPOCHS,

        batch_size=BATCH_SIZE,

        callbacks=[
            early_stopping,
            reduce_lr
        ],

        verbose=1

    )

    training_time = time.time() - start_time

    # ارزیابی روی داده تست
    test_loss, character_accuracy = model.evaluate(

        X_test,
        Y_test,

        verbose=0

    )

    exact_accuracy = calculate_exact_accuracy(

        model,
        X_test,
        Y_test

    )

    # ذخیره مدل
    model_path = os.path.join(

        MODELS_PATH,

        architecture,

        f"{architecture}_{operation}.keras"

    )

    model.save(model_path)

    # ذخیره نمودارها
    save_training_plots(
        history,
        architecture,
        operation
    )

    print("\nTest Results")

    print(
        f"Test Loss: {test_loss:.6f}"
    )

    print(
        f"Character Accuracy: {character_accuracy:.4f}"
    )

    print(
        f"Exact Match Accuracy: {exact_accuracy:.4f}"
    )

    print(
        f"Training Time: {training_time:.2f} seconds"
    )

    print(
        f"Model saved: {model_path}"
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
# 11. Main Experiment
######################

architectures = [
    "CNN",
    "RNN",
    "GRU"
]

operations = [
    "multiplication",
    "division"
]

all_results = []

for operation in operations:

    print("\n\n")
    print("#" * 75)

    print(
        f"GENERATING DATASET: {operation.upper()}"
    )

    print("#" * 75)

    # تولید دیتاست مستقل برای هر عملیات
    X_train, Y_train = generate_dataset(
        operation,
        NUM_TRAIN
    )

    X_val, Y_val = generate_dataset(
        operation,
        NUM_VALIDATION
    )

    X_test, Y_test = generate_dataset(
        operation,
        NUM_TEST
    )

    print("\nDataset Shapes")

    print("X_train:", X_train.shape)
    print("Y_train:", Y_train.shape)

    print("X_val:", X_val.shape)
    print("Y_val:", Y_val.shape)

    print("X_test:", X_test.shape)
    print("Y_test:", Y_test.shape)

    # آموزش سه معماری برای عملیات جاری
    for architecture in architectures:

        result = train_and_evaluate(

            architecture,

            operation,

            X_train,
            Y_train,

            X_val,
            Y_val,

            X_test,
            Y_test

        )

        all_results.append(result)

    # آزادسازی حافظه
    del X_train
    del Y_train

    del X_val
    del Y_val

    del X_test
    del Y_test

    keras.backend.clear_session()

######################
# 12. Save Comparison CSV
######################

csv_path = os.path.join(

    RESULTS_PATH,

    "Multiplication_Division_Comparison.csv"

)

with open(

    csv_path,

    "w",

    newline="",

    encoding="utf-8-sig"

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
# 13. Final Results
######################

print("\n\n")

print("=" * 75)

print("FINAL MULTIPLICATION AND DIVISION RESULTS")

print("=" * 75)

print(

    f"{'Architecture':<15}"

    f"{'Operation':<20}"

    f"{'Character Acc':<18}"

    f"{'Exact Match':<15}"

)

print("-" * 75)

for result in all_results:

    print(

        f"{result['Architecture']:<15}"

        f"{result['Operation']:<20}"

        f"{result['Character_Accuracy'] * 100:.2f}%"
        f"{'':<12}"

        f"{result['Exact_Match_Accuracy'] * 100:.2f}%"

    )

print("-" * 75)

print("\nAll experiments completed.")

print("\nModels saved in:")
print(MODELS_PATH)

print("\nPlots saved in:")
print(PLOTS_PATH)

print("\nComparison file:")
print(csv_path)
