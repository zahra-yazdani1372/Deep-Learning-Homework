#Exercise_05_Generate_Results

###################### 1. IMPORT LIBRARIES ######################

import os
import csv
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow import keras


###################### 2. PROJECT SETTINGS ######################

PROJECT_PATH = r"G:\Deep-Learning-Practice\Exercise-05"

RESULTS_PATH = os.path.join(PROJECT_PATH, "results")
FIGURES_PATH = os.path.join(PROJECT_PATH, "figures")

os.makedirs(RESULTS_PATH, exist_ok=True)
os.makedirs(FIGURES_PATH, exist_ok=True)

TRAINING_SIZE = 50000
TEST_SIZE = 5000

INPUT_LENGTH = 7
OUTPUT_LENGTH = 4

CHARS = '0123456789+-'
NUM_CHARS = len(CHARS)

np.random.seed(42)
tf.random.set_seed(42)


###################### 3. CHARACTER TABLE ######################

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

    def encode(self, text):

        encoded = np.zeros(
            (len(text), len(self.chars)),
            dtype=np.float32
        )

        for position, char in enumerate(text):
            encoded[position, self.char_to_index[char]] = 1

        return encoded

    def decode(self, encoded):

        indices = np.argmax(encoded, axis=-1)

        return ''.join(
            self.index_to_char[int(index)]
            for index in indices
        )


ct = CharacterTable(CHARS)


###################### 4. RECREATE ORIGINAL DATASET ######################

def generate_dataset(operation, number_of_samples, used_questions, seed):

    rng = np.random.default_rng(seed)

    questions = []
    answers = []

    while len(questions) < number_of_samples:

        a = int(rng.integers(100, 1000))
        b = int(rng.integers(100, 1000))

        question = f'{a}{operation}{b}'

        if question in used_questions:
            continue

        used_questions.add(question)

        if operation == '+':

            result = a + b
            answer = f'{result:04d}'

        elif operation == '-':

            result = a - b

            if result < 0:
                answer = '-' + f'{abs(result):03d}'
            else:
                answer = f'{result:04d}'

        questions.append(question)
        answers.append(answer)

    return questions, answers


###################### 5. CREATE ADDITION TEST DATA ######################

used_addition = set()

addition_train_questions, addition_train_answers = generate_dataset(
    '+', TRAINING_SIZE, used_addition, 42
)

addition_test_questions, addition_test_answers = generate_dataset(
    '+', TEST_SIZE, used_addition, 43
)


###################### 6. CREATE SUBTRACTION TEST DATA ######################

used_subtraction = set()

subtraction_train_questions, subtraction_train_answers = generate_dataset(
    '-', TRAINING_SIZE, used_subtraction, 44
)

subtraction_test_questions, subtraction_test_answers = generate_dataset(
    '-', TEST_SIZE, used_subtraction, 45
)


###################### 7. ONE-HOT ENCODING ######################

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


X_add_test, Y_add_test = encode_dataset(
    addition_test_questions,
    addition_test_answers
)

X_sub_test, Y_sub_test = encode_dataset(
    subtraction_test_questions,
    subtraction_test_answers
)


###################### 8. LOAD SAVED MODELS ######################

addition_path = os.path.join(
    PROJECT_PATH,
    "Addition_MLP_Model.keras"
)

subtraction_path = os.path.join(
    PROJECT_PATH,
    "Subtraction_MLP_Model.keras"
)

if not os.path.exists(addition_path):
    raise FileNotFoundError(addition_path)

if not os.path.exists(subtraction_path):
    raise FileNotFoundError(subtraction_path)

print("\nLoading saved models...")

model_addition = keras.models.load_model(addition_path)

model_subtraction = keras.models.load_model(subtraction_path)

print("Both models loaded successfully.")


###################### 9. EVALUATION FUNCTION ######################

def evaluate_model(model, X_test, Y_test):

    test_loss, keras_accuracy = model.evaluate(
        X_test,
        Y_test,
        verbose=0
    )

    predictions = model.predict(
        X_test,
        verbose=0
    )

    predicted_indices = np.argmax(predictions, axis=-1)

    true_indices = np.argmax(Y_test, axis=-1)

    # Character Accuracy
    character_accuracy = np.mean(
        predicted_indices == true_indices
    )

    # Exact Match Accuracy
    correct_samples = np.all(
        predicted_indices == true_indices,
        axis=1
    )

    exact_match_accuracy = np.mean(correct_samples)

    predicted_strings = [
        ct.decode(prediction)
        for prediction in predictions
    ]

    return (
        test_loss,
        character_accuracy,
        exact_match_accuracy,
        predicted_strings,
        correct_samples
    )


###################### 10. EVALUATE ADDITION ######################

print("\nEvaluating Addition Model...")

(
    add_loss,
    add_char_accuracy,
    add_exact_accuracy,
    add_predictions,
    add_correct
) = evaluate_model(
    model_addition,
    X_add_test,
    Y_add_test
)


###################### 11. EVALUATE SUBTRACTION ######################

print("\nEvaluating Subtraction Model...")

(
    sub_loss,
    sub_char_accuracy,
    sub_exact_accuracy,
    sub_predictions,
    sub_correct
) = evaluate_model(
    model_subtraction,
    X_sub_test,
    Y_sub_test
)


###################### 12. DISPLAY RESULTS ######################

print("\n========== FINAL EVALUATION RESULTS ==========")

print("\nADDITION")
print("Test Loss:", add_loss)
print("Character Accuracy:", add_char_accuracy)
print("Exact Match Accuracy:", add_exact_accuracy)

print("\nSUBTRACTION")
print("Test Loss:", sub_loss)
print("Character Accuracy:", sub_char_accuracy)
print("Exact Match Accuracy:", sub_exact_accuracy)


###################### 13. SAVE SUMMARY CSV ######################

summary_path = os.path.join(
    RESULTS_PATH,
    "Exercise_05_Evaluation_Summary.csv"
)

summary_rows = [
    {
        "Operation": "Addition",
        "Test_Samples": TEST_SIZE,
        "Test_Loss": add_loss,
        "Character_Accuracy": add_char_accuracy,
        "Exact_Match_Accuracy": add_exact_accuracy
    },
    {
        "Operation": "Subtraction",
        "Test_Samples": TEST_SIZE,
        "Test_Loss": sub_loss,
        "Character_Accuracy": sub_char_accuracy,
        "Exact_Match_Accuracy": sub_exact_accuracy
    }
]

with open(
    summary_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=summary_rows[0].keys()
    )

    writer.writeheader()
    writer.writerows(summary_rows)

print("\nSummary CSV saved:")
print(summary_path)


###################### 14. SAVE DETAILED PREDICTIONS ######################

detailed_path = os.path.join(
    RESULTS_PATH,
    "Exercise_05_Detailed_Predictions.csv"
)

detailed_rows = []

# Addition predictions
for i in range(TEST_SIZE):

    detailed_rows.append({
        "Operation": "Addition",
        "Input": addition_test_questions[i],
        "Expected_Output": addition_test_answers[i],
        "Predicted_Output": add_predictions[i],
        "Correct": bool(add_correct[i])
    })

# Subtraction predictions
for i in range(TEST_SIZE):

    detailed_rows.append({
        "Operation": "Subtraction",
        "Input": subtraction_test_questions[i],
        "Expected_Output": subtraction_test_answers[i],
        "Predicted_Output": sub_predictions[i],
        "Correct": bool(sub_correct[i])
    })

with open(
    detailed_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=detailed_rows[0].keys()
    )

    writer.writeheader()
    writer.writerows(detailed_rows)

print("\nDetailed predictions saved:")
print(detailed_path)


###################### 15. PLOT TEST ACCURACY ######################

operations = ["Addition", "Subtraction"]

character_values = [
    add_char_accuracy * 100,
    sub_char_accuracy * 100
]

exact_values = [
    add_exact_accuracy * 100,
    sub_exact_accuracy * 100
]

x = np.arange(len(operations))
width = 0.35

plt.figure(figsize=(9, 6))

plt.bar(
    x - width / 2,
    character_values,
    width,
    label="Character Accuracy"
)

plt.bar(
    x + width / 2,
    exact_values,
    width,
    label="Exact Match Accuracy"
)

plt.xticks(x, operations)
plt.ylabel("Accuracy (%)")
plt.title("Exercise 05 - Test Accuracy Comparison")
plt.ylim(0, 105)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

accuracy_plot_path = os.path.join(
    FIGURES_PATH,
    "Exercise_05_Test_Accuracy.png"
)

plt.savefig(
    accuracy_plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nAccuracy plot saved:")
print(accuracy_plot_path)


###################### 16. PLOT TEST LOSS ######################

loss_values = [add_loss, sub_loss]

plt.figure(figsize=(8, 5))

plt.bar(
    operations,
    loss_values
)

plt.ylabel("Test Loss")
plt.title("Exercise 05 - Test Loss Comparison")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

loss_plot_path = os.path.join(
    FIGURES_PATH,
    "Exercise_05_Test_Loss.png"
)

plt.savefig(
    loss_plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nLoss plot saved:")
print(loss_plot_path)


###################### 17. FINAL STATUS ######################

print("\n============================================")
print("EXERCISE 05 RESULTS GENERATED SUCCESSFULLY")
print("============================================")

print("\nResults folder:")
print(RESULTS_PATH)

print("\nFigures folder:")
print(FIGURES_PATH)

print("\nModels were loaded and evaluated.")
print("No model training was performed.")
