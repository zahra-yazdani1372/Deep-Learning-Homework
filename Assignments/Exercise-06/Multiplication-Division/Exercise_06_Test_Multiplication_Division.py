#Exercise_06_Test_Multiplication_Division

######################
# Exercise 06
# Challenge Test for Multiplication and Division
# CNN, RNN, GRU
######################

import os
import csv
import numpy as np
import tensorflow as tf
from tensorflow import keras
from datetime import datetime

######################
# 1. Project Settings
######################

PROJECT_PATH = r"G:\Deep-Learning-Practice\Exercise-06-Multiplication-Division"

VOCAB = "0123456789*/"
CHAR_TO_INDEX = {char: i for i, char in enumerate(VOCAB)}
INDEX_TO_CHAR = {i: char for i, char in enumerate(VOCAB)}

NUM_CHARS = len(VOCAB)

MODEL_TYPES = ["CNN", "RNN", "GRU"]
OPERATIONS = ["multiplication", "division"]

MODEL_PATHS = {
    "CNN": {
        "multiplication": os.path.join(
            PROJECT_PATH, "models", "CNN", "CNN_multiplication.keras"
        ),
        "division": os.path.join(
            PROJECT_PATH, "models", "CNN", "CNN_division.keras"
        )
    },
    "RNN": {
        "multiplication": os.path.join(
            PROJECT_PATH, "models", "RNN", "RNN_multiplication.keras"
        ),
        "division": os.path.join(
            PROJECT_PATH, "models", "RNN", "RNN_division.keras"
        )
    },
    "GRU": {
        "multiplication": os.path.join(
            PROJECT_PATH, "models", "GRU", "GRU_multiplication.keras"
        ),
        "division": os.path.join(
            PROJECT_PATH, "models", "GRU", "GRU_division.keras"
        )
    }
}

RESULTS_PATH = os.path.join(PROJECT_PATH, "results")
os.makedirs(RESULTS_PATH, exist_ok=True)

######################
# 2. Challenge Test Cases
######################

# هر ورودی شامل دو عدد سه رقمی است.

MULTIPLICATION_CASES = [
    (100, 100),
    (999, 999),
    (100, 999),
    (111, 111),
    (123, 456),
    (999, 100),
    (500, 500),
    (101, 101),
    (250, 400),
    (333, 333),
    (777, 111),
    (909, 909),
    (125, 125),
    (256, 256),
    (999, 998),
    (100, 101),
    (321, 123),
    (555, 555),
    (888, 777),
    (432, 234)
]

DIVISION_CASES = [
    (864, 123),
    (999, 100),
    (100, 999),
    (999, 999),
    (500, 250),
    (999, 333),
    (777, 111),
    (100, 100),
    (101, 100),
    (999, 998),
    (998, 999),
    (456, 123),
    (789, 123),
    (888, 111),
    (900, 300),
    (100, 200),
    (200, 999),
    (999, 500),
    (500, 999),
    (999, 101)
]

######################
# 3. Encode Input
######################

def encode_input(a, b, operation):

    if operation == "multiplication":
        expression = f"{a}*{b}"
    else:
        expression = f"{a}/{b}"

    # ورودی باید دقیقاً 7 کاراکتر باشد.
    expression = expression.zfill(7)

    encoded = np.zeros((7, NUM_CHARS), dtype=np.float32)

    for position, char in enumerate(expression):
        encoded[position, CHAR_TO_INDEX[char]] = 1.0

    return encoded, expression


######################
# 4. Expected Output
######################

def get_expected_output(a, b, operation):

    if operation == "multiplication":

        # حاصل ضرب به صورت 6 رقمی
        return f"{a * b:06d}"

    else:

        # سه رقم اول: خارج قسمت
        # سه رقم دوم: باقی مانده
        quotient = a // b
        remainder = a % b

        return f"{quotient:03d}{remainder:03d}"


######################
# 5. Decode Prediction
######################

def decode_prediction(prediction):

    predicted_indices = np.argmax(prediction, axis=-1)

    predicted_string = "".join(
        INDEX_TO_CHAR[int(index)]
        for index in predicted_indices
    )

    return predicted_string


######################
# 6. Load Saved Models
######################

def load_saved_models():

    loaded_models = {}

    print("\n" + "=" * 65)
    print("LOADING SAVED MODELS")
    print("=" * 65)

    for architecture in MODEL_TYPES:

        loaded_models[architecture] = {}

        for operation in OPERATIONS:

            model_path = MODEL_PATHS[architecture][operation]

            print(f"\nLoading {architecture} - {operation}")

            if not os.path.exists(model_path):
                raise FileNotFoundError(
                    f"Model file not found:\n{model_path}"
                )

            model = keras.models.load_model(model_path)

            loaded_models[architecture][operation] = model

            print("Model loaded successfully.")

    return loaded_models


######################
# 7. Run Challenge Test
######################

def run_challenge_test(models):

    detailed_results = []
    summary_results = []

    for architecture in MODEL_TYPES:

        for operation in OPERATIONS:

            print("\n" + "=" * 75)
            print(f"ARCHITECTURE: {architecture}")
            print(f"OPERATION: {operation.upper()}")
            print("=" * 75)

            model = models[architecture][operation]

            if operation == "multiplication":
                test_cases = MULTIPLICATION_CASES
            else:
                test_cases = DIVISION_CASES

            correct_count = 0
            total_count = len(test_cases)

            for a, b in test_cases:

                # ساخت ورودی
                encoded_input, expression = encode_input(
                    a, b, operation
                )

                # اضافه کردن بعد batch
                input_batch = np.expand_dims(
                    encoded_input, axis=0
                )

                # پیش بینی مدل
                prediction = model.predict(
                    input_batch,
                    verbose=0
                )

                predicted_output = decode_prediction(
                    prediction[0]
                )

                # محاسبه پاسخ صحیح
                expected_output = get_expected_output(
                    a, b, operation
                )

                # بررسی تطابق کامل خروجی
                is_correct = (
                    predicted_output == expected_output
                )

                if is_correct:
                    correct_count += 1
                    status = "CORRECT"
                else:
                    status = "WRONG"

                # نمایش نتیجه
                print(
                    f"{expression} | "
                    f"Expected: {expected_output} | "
                    f"Predicted: {predicted_output} | "
                    f"{status}"
                )

                # ذخیره جزئیات
                detailed_results.append({
                    "Architecture": architecture,
                    "Operation": operation,
                    "Input": expression,
                    "Expected_Output": expected_output,
                    "Predicted_Output": predicted_output,
                    "Correct": is_correct
                })

            # محاسبه دقت
            accuracy = correct_count / total_count

            print("-" * 75)
            print(
                f"Correct: {correct_count}/{total_count}"
            )
            print(
                f"Exact Match Accuracy: {accuracy * 100:.2f}%"
            )

            summary_results.append({
                "Architecture": architecture,
                "Operation": operation,
                "Correct_Predictions": correct_count,
                "Total_Test_Cases": total_count,
                "Exact_Match_Accuracy": accuracy
            })

    return detailed_results, summary_results


######################
# 8. Save Detailed Results
######################

def save_detailed_results(results):

    file_path = os.path.join(
        RESULTS_PATH,
        "Multiplication_Division_Challenge_Detailed.csv"
    )

    fieldnames = [
        "Architecture",
        "Operation",
        "Input",
        "Expected_Output",
        "Predicted_Output",
        "Correct"
    ]

    with open(
        file_path,
        mode="w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nDetailed results saved:")
    print(file_path)


######################
# 9. Save Summary Results
######################

def save_summary_results(results):

    file_path = os.path.join(
        RESULTS_PATH,
        "Multiplication_Division_Challenge_Summary.csv"
    )

    fieldnames = [
        "Architecture",
        "Operation",
        "Correct_Predictions",
        "Total_Test_Cases",
        "Exact_Match_Accuracy"
    ]

    with open(
        file_path,
        mode="w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nSummary results saved:")
    print(file_path)


######################
# 10. Display Final Comparison
######################

def display_final_comparison(results):

    print("\n\n")
    print("=" * 85)
    print("FINAL CHALLENGE TEST COMPARISON")
    print("=" * 85)

    print(
        f"{'Architecture':<15}"
        f"{'Operation':<20}"
        f"{'Correct':<15}"
        f"{'Accuracy':<15}"
    )

    print("-" * 85)

    for result in results:

        print(
            f"{result['Architecture']:<15}"
            f"{result['Operation']:<20}"
            f"{result['Correct_Predictions']}/"
            f"{result['Total_Test_Cases']:<13}"
            f"{result['Exact_Match_Accuracy'] * 100:.2f}%"
        )

    print("=" * 85)


######################
# 11. Main Program
######################

def main():

    print("\n")
    print("=" * 75)
    print("EXERCISE 06 - MULTIPLICATION AND DIVISION")
    print("CHALLENGE TEST")
    print("=" * 75)

    print("\nThis program evaluates saved models.")
    print("No model training will be performed.")

    # بارگذاری مدل‌ها
    models = load_saved_models()

    # اجرای تست
    detailed_results, summary_results = run_challenge_test(
        models
    )

    # ذخیره نتایج
    save_detailed_results(detailed_results)
    save_summary_results(summary_results)

    # نمایش مقایسه نهایی
    display_final_comparison(summary_results)

    print("\n")
    print("=" * 75)
    print("CHALLENGE TEST COMPLETED SUCCESSFULLY")
    print("=" * 75)

    print("\nResults folder:")
    print(RESULTS_PATH)


if __name__ == "__main__":
    main()
