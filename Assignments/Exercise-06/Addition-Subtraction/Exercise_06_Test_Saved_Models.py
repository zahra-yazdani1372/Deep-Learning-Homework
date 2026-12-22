#Exercise_06_Test_Saved_Models

######################
# Exercise 06
# Testing Saved CNN, RNN and GRU Models
# Addition and Subtraction
######################

import os
import csv
import numpy as np
from tensorflow import keras

######################
# 1. Project Paths
######################

PROJECT_PATH = r"G:\Deep-Learning-Practice\Exercise-06"

MODELS_PATH = os.path.join(PROJECT_PATH, "models")
RESULTS_PATH = os.path.join(PROJECT_PATH, "results")

os.makedirs(RESULTS_PATH, exist_ok=True)

######################
# 2. Character Vocabulary
######################

CHARS = "0123456789+-"

CHAR_TO_INDEX = {
    char: index
    for index, char in enumerate(CHARS)
}

INDEX_TO_CHAR = {
    index: char
    for char, index in CHAR_TO_INDEX.items()
}

NUM_CHARS = len(CHARS)

######################
# 3. Challenge Test Cases
######################

addition_cases = [
    (100, 100),
    (999, 999),
    (100, 999),
    (555, 555),
    (123, 456),
    (789, 111),
    (908, 91),
    (500, 500),
    (777, 222),
    (321, 678),
    (111, 888),
    (900, 100),
    (456, 543),
    (999, 100),
    (101, 899),
    (234, 765),
    (678, 321),
    (888, 111),
    (199, 801),
    (333, 666)
]

subtraction_cases = [
    (999, 100),
    (100, 999),
    (500, 500),
    (101, 999),
    (999, 998),
    (100, 101),
    (900, 100),
    (456, 123),
    (123, 456),
    (888, 111),
    (777, 222),
    (321, 678),
    (999, 999),
    (100, 100),
    (234, 765),
    (678, 321),
    (555, 444),
    (200, 999),
    (900, 899),
    (700, 701)
]

######################
# 4. Prepare Input
######################

def encode_input(expression):

    encoded = np.zeros(
        (1, 7, NUM_CHARS),
        dtype=np.float32
    )

    for position, char in enumerate(expression):

        encoded[0, position, CHAR_TO_INDEX[char]] = 1

    return encoded


######################
# 5. Decode Model Output
######################

def decode_output(prediction):

    predicted_indices = np.argmax(
        prediction,
        axis=-1
    )[0]

    return "".join(
        INDEX_TO_CHAR[index]
        for index in predicted_indices
    )


######################
# 6. Generate Test Data
######################

def generate_test_cases(operation):

    cases = []

    if operation == "addition":

        for a, b in addition_cases:

            expression = f"{a:03d}+{b:03d}"
            expected = f"{a + b:04d}"

            cases.append((expression, expected))

    elif operation == "subtraction":

        for a, b in subtraction_cases:

            expression = f"{a:03d}-{b:03d}"

            result = a - b

            if result < 0:
                expected = "-" + f"{abs(result):03d}"
            else:
                expected = f"{result:04d}"

            cases.append((expression, expected))

    return cases


######################
# 7. Load Saved Model
######################

def load_saved_model(architecture, operation):

    model_path = os.path.join(
        MODELS_PATH,
        architecture,
        f"{architecture}_{operation}.keras"
    )

    if not os.path.exists(model_path):

        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    print(f"\nLoading: {model_path}")

    return keras.models.load_model(model_path)


######################
# 8. Test One Model
######################

def test_model(model, architecture, operation):

    test_cases = generate_test_cases(operation)

    correct_predictions = 0

    print("\n" + "=" * 75)
    print(f"{architecture} - {operation.upper()}")
    print("=" * 75)

    print(
        f"{'Input':<12}"
        f"{'Expected':<12}"
        f"{'Predicted':<12}"
        f"{'Result':<12}"
    )

    print("-" * 75)

    results = []

    for expression, expected in test_cases:

        x = encode_input(expression)

        prediction = model.predict(
            x,
            verbose=0
        )

        predicted = decode_output(prediction)

        is_correct = predicted == expected

        if is_correct:
            correct_predictions += 1

        status = "CORRECT" if is_correct else "WRONG"

        print(
            f"{expression:<12}"
            f"{expected:<12}"
            f"{predicted:<12}"
            f"{status:<12}"
        )

        results.append({
            "Architecture": architecture,
            "Operation": operation,
            "Input": expression,
            "Expected": expected,
            "Predicted": predicted,
            "Correct": is_correct
        })

    accuracy = (
        correct_predictions / len(test_cases)
    ) * 100

    print("-" * 75)

    print(
        f"Correct predictions: "
        f"{correct_predictions}/{len(test_cases)}"
    )

    print(f"Exact Match Accuracy: {accuracy:.2f}%")

    return results, accuracy


######################
# 9. Test All Six Models
######################

architectures = ["CNN", "RNN", "GRU"]

operations = ["addition", "subtraction"]

all_results = []

summary = []

for architecture in architectures:

    for operation in operations:

        print("\n\n" + "#" * 75)
        print(f"Testing {architecture} - {operation}")
        print("#" * 75)

        try:

            model = load_saved_model(
                architecture,
                operation
            )

            results, accuracy = test_model(
                model,
                architecture,
                operation
            )

            all_results.extend(results)

            summary.append({
                "Architecture": architecture,
                "Operation": operation,
                "Correct": sum(
                    row["Correct"] for row in results
                ),
                "Total": len(results),
                "Exact_Match_Accuracy": accuracy
            })

            del model

        except Exception as error:

            print(
                f"\nERROR in {architecture} - {operation}:"
            )

            print(error)


######################
# 10. Save Detailed Results
######################

detailed_csv = os.path.join(
    RESULTS_PATH,
    "Challenge_Test_Detailed_Results.csv"
)

with open(
    detailed_csv,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "Architecture",
            "Operation",
            "Input",
            "Expected",
            "Predicted",
            "Correct"
        ]
    )

    writer.writeheader()
    writer.writerows(all_results)


######################
# 11. Save Summary Results
######################

summary_csv = os.path.join(
    RESULTS_PATH,
    "Challenge_Test_Summary.csv"
)

with open(
    summary_csv,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "Architecture",
            "Operation",
            "Correct",
            "Total",
            "Exact_Match_Accuracy"
        ]
    )

    writer.writeheader()
    writer.writerows(summary)


######################
# 12. Final Comparison
######################

print("\n\n" + "=" * 75)
print("FINAL CHALLENGE TEST RESULTS")
print("=" * 75)

print(
    f"{'Architecture':<15}"
    f"{'Operation':<15}"
    f"{'Correct':<12}"
    f"{'Accuracy':<12}"
)

print("-" * 75)

for row in summary:

    print(
        f"{row['Architecture']:<15}"
        f"{row['Operation']:<15}"
        f"{row['Correct']}/{row['Total']:<10}"
        f"{row['Exact_Match_Accuracy']:.2f}%"
    )

print("-" * 75)

print("\nTesting completed.")

print("\nDetailed results:")
print(detailed_csv)

print("\nSummary results:")
print(summary_csv)

print("\nNo model was retrained.")
