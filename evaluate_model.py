import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ============================================================
# WEEK 8 - EVALUATION + ERROR ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("WEEK 8 - SENTIMENT MODEL EVALUATION & ERROR ANALYSIS")
print("=" * 70)


# ============================================================
# 1. FILE PATHS
# ============================================================

DATASET_PATH = "dataset.csv"
MODEL_PATH = "model/sentiment_model.pkl"

ERROR_ANALYSIS_FILE = "error_analysis.csv"
CONFIDENCE_FILE = "confidence_analysis.csv"
SPECIAL_CASES_FILE = "special_cases.csv"
RESULT_FILE = "evaluation_results.txt"


# ============================================================
# 2. CHECK FILES
# ============================================================

print("\n[1] Checking required files...")

if not os.path.exists(DATASET_PATH):
    print("ERROR: dataset.csv not found!")
    print("Make sure dataset.csv is inside the Week8 folder.")
    exit()

if not os.path.exists(MODEL_PATH):
    print("ERROR: sentiment_model.pkl not found!")
    print("Make sure the model is inside the model folder.")
    exit()

print("Dataset found:", DATASET_PATH)
print("Model found:", MODEL_PATH)


# ============================================================
# 3. LOAD DATASET
# ============================================================

print("\n[2] Loading dataset...")

df = pd.read_csv(DATASET_PATH)

# Remove empty rows
df = df.dropna(subset=["text", "sentiment"])

# Convert to string
df["text"] = df["text"].astype(str)
df["sentiment"] = df["sentiment"].astype(str)

print("Dataset loaded successfully!")
print("Total records:", len(df))

print("\nDataset columns:")
print(df.columns.tolist())

print("\nSentiment distribution:")
print(df["sentiment"].value_counts())


# ============================================================
# 4. INPUT AND OUTPUT
# ============================================================

X = df["text"]
y = df["sentiment"]


# ============================================================
# 5. SPLIT DATASET
# ============================================================

print("\n[3] Splitting dataset...")

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )
except ValueError:
    # Fallback for very small datasets
    print("Warning: Stratified split could not be used.")
    print("Using normal train-test split instead.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42
    )

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# ============================================================
# 6. LOAD TRAINED MODEL
# ============================================================

print("\n[4] Loading trained sentiment model...")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")
print("Model type:", type(model).__name__)


# ============================================================
# 7. MAKE PREDICTIONS
# ============================================================

print("\n[5] Making predictions...")

predictions = model.predict(X_test)

print("Predictions completed!")


# ============================================================
# 8. CONFIDENCE SCORES
# ============================================================

print("\n[6] Calculating prediction confidence...")

confidence_scores = []

if hasattr(model, "predict_proba"):

    probabilities = model.predict_proba(X_test)

    for row in probabilities:
        confidence_scores.append(float(max(row)))

else:

    # Fallback if model does not support probability
    confidence_scores = [1.0] * len(predictions)


# ============================================================
# 9. CREATE RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame({
    "text": X_test.values,
    "actual_sentiment": y_test.values,
    "predicted_sentiment": predictions,
    "confidence": confidence_scores
})

# Prediction correctness
results_df["correct"] = (
    results_df["actual_sentiment"]
    == results_df["predicted_sentiment"]
)


# ============================================================
# 10. ACCURACY
# ============================================================

accuracy = accuracy_score(
    results_df["actual_sentiment"],
    results_df["predicted_sentiment"]
)

print("\n" + "=" * 70)
print("MODEL EVALUATION")
print("=" * 70)

print("\nAccuracy:", round(accuracy * 100, 2), "%")


# ============================================================
# 11. CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

report = classification_report(
    results_df["actual_sentiment"],
    results_df["predicted_sentiment"],
    zero_division=0
)

print(report)


# ============================================================
# 12. CONFUSION MATRIX
# ============================================================

print("=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

labels = sorted(
    list(
        set(results_df["actual_sentiment"])
        | set(results_df["predicted_sentiment"])
    )
)

cm = confusion_matrix(
    results_df["actual_sentiment"],
    results_df["predicted_sentiment"],
    labels=labels
)

print("\nLabels:", labels)
print("\nConfusion Matrix:")

print(cm)


# ============================================================
# 13. FALSE POSITIVE ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("FALSE POSITIVE ANALYSIS")
print("=" * 70)

# Positive predicted but actual sentiment is not Positive
false_positive_df = results_df[
    (
        results_df["predicted_sentiment"].str.lower() == "positive"
    )
    &
    (
        results_df["actual_sentiment"].str.lower() != "positive"
    )
].copy()

print(
    "\nTotal False Positives:",
    len(false_positive_df)
)

if len(false_positive_df) > 0:

    print("\nFalse Positive Examples:")

    for _, row in false_positive_df.iterrows():

        print("\nText:", row["text"])
        print("Actual:", row["actual_sentiment"])
        print("Predicted:", row["predicted_sentiment"])
        print("Confidence:", round(row["confidence"], 3))

else:

    print("\nNo false positive cases found.")


# ============================================================
# 14. FALSE NEGATIVE ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("FALSE NEGATIVE ANALYSIS")
print("=" * 70)

# Negative predicted but actual sentiment is Positive
false_negative_df = results_df[
    (
        results_df["actual_sentiment"].str.lower() == "positive"
    )
    &
    (
        results_df["predicted_sentiment"].str.lower() != "positive"
    )
].copy()

print(
    "\nTotal False Negatives:",
    len(false_negative_df)
)

if len(false_negative_df) > 0:

    print("\nFalse Negative Examples:")

    for _, row in false_negative_df.iterrows():

        print("\nText:", row["text"])
        print("Actual:", row["actual_sentiment"])
        print("Predicted:", row["predicted_sentiment"])
        print("Confidence:", round(row["confidence"], 3))

else:

    print("\nNo false negative cases found.")


# ============================================================
# 15. ALL INCORRECT PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("INCORRECT PREDICTION ANALYSIS")
print("=" * 70)

error_df = results_df[
    results_df["correct"] == False
].copy()

print(
    "\nTotal Incorrect Predictions:",
    len(error_df)
)

if len(error_df) > 0:

    print("\nIncorrect Prediction Examples:")

    for _, row in error_df.head(20).iterrows():

        print("\nText:", row["text"])
        print("Actual:", row["actual_sentiment"])
        print("Predicted:", row["predicted_sentiment"])
        print("Confidence:", round(row["confidence"], 3))

else:

    print("\nNo incorrect predictions found.")


# ============================================================
# 16. SARCASM DETECTION
# ============================================================

print("\n" + "=" * 70)
print("SARCASM CASE ANALYSIS")
print("=" * 70)


sarcasm_patterns = [
    "yeah right",
    "sure",
    "great job",
    "just perfect",
    "perfect",
    "love waiting",
    "what a surprise",
    "thanks for nothing",
    "oh great",
    "brilliant",
    "amazing",
    "wonderful",
    "exactly what i needed",
    "couldn't be better",
    "best day ever"
]


def detect_sarcasm(text):

    text_lower = text.lower()

    for pattern in sarcasm_patterns:

        if pattern in text_lower:
            return True

    return False


results_df["possible_sarcasm"] = results_df["text"].apply(
    detect_sarcasm
)


sarcasm_df = results_df[
    results_df["possible_sarcasm"] == True
].copy()


print(
    "\nPossible sarcasm cases:",
    len(sarcasm_df)
)

if len(sarcasm_df) > 0:

    print("\nDetected Sarcasm Cases:")

    for _, row in sarcasm_df.iterrows():

        print("\nText:", row["text"])
        print("Actual:", row["actual_sentiment"])
        print("Predicted:", row["predicted_sentiment"])
        print("Confidence:", round(row["confidence"], 3))

else:

    print("\nNo possible sarcasm cases detected.")


# ============================================================
# 17. AMBIGUOUS SENTIMENT ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("AMBIGUOUS SENTIMENT ANALYSIS")
print("=" * 70)


ambiguous_patterns = [
    "okay",
    "ok",
    "fine",
    "not bad",
    "could be better",
    "average",
    "so so",
    "mixed",
    "decent",
    "nothing special",
    "not sure",
    "maybe",
    "somewhat",
    "kind of",
    "sort of",
    "it depends",
    "acceptable"
]


def detect_ambiguous(text):

    text_lower = text.lower()

    for pattern in ambiguous_patterns:

        if pattern in text_lower:
            return True

    return False


results_df["ambiguous_sentiment"] = results_df["text"].apply(
    detect_ambiguous
)


ambiguous_df = results_df[
    results_df["ambiguous_sentiment"] == True
].copy()


print(
    "\nAmbiguous sentiment cases:",
    len(ambiguous_df)
)

if len(ambiguous_df) > 0:

    print("\nAmbiguous Examples:")

    for _, row in ambiguous_df.iterrows():

        print("\nText:", row["text"])
        print("Actual:", row["actual_sentiment"])
        print("Predicted:", row["predicted_sentiment"])
        print("Confidence:", round(row["confidence"], 3))

else:

    print("\nNo ambiguous sentiment cases detected.")


# ============================================================
# 18. CONFIDENCE FILTERING
# ============================================================

print("\n" + "=" * 70)
print("CONFIDENCE FILTERING")
print("=" * 70)


# Confidence threshold
CONFIDENCE_THRESHOLD = 0.60


print(
    "\nConfidence Threshold:",
    CONFIDENCE_THRESHOLD
)


results_df["confidence_status"] = results_df["confidence"].apply(
    lambda x:
    "ACCEPTED"
    if x >= CONFIDENCE_THRESHOLD
    else "LOW_CONFIDENCE"
)


low_confidence_df = results_df[
    results_df["confidence"] < CONFIDENCE_THRESHOLD
].copy()


accepted_df = results_df[
    results_df["confidence"] >= CONFIDENCE_THRESHOLD
].copy()


print(
    "\nAccepted predictions:",
    len(accepted_df)
)

print(
    "Low-confidence predictions:",
    len(low_confidence_df)
)


# ============================================================
# 19. LOW CONFIDENCE CASES
# ============================================================

if len(low_confidence_df) > 0:

    print("\nLow-confidence examples:")

    for _, row in low_confidence_df.iterrows():

        print("\nText:", row["text"])
        print("Actual:", row["actual_sentiment"])
        print("Predicted:", row["predicted_sentiment"])
        print("Confidence:", round(row["confidence"], 3))
        print("Status: LOW_CONFIDENCE")

else:

    print("\nNo low-confidence cases found.")


# ============================================================
# 20. CONFIDENCE ANALYSIS
# ============================================================

if len(results_df) > 0:

    average_confidence = results_df["confidence"].mean()

    high_confidence_count = len(
        results_df[
            results_df["confidence"] >= 0.80
        ]
    )

    medium_confidence_count = len(
        results_df[
            (
                results_df["confidence"] >= 0.60
            )
            &
            (
                results_df["confidence"] < 0.80
            )
        ]
    )

    low_confidence_count = len(
        results_df[
            results_df["confidence"] < 0.60
        ]
    )

else:

    average_confidence = 0
    high_confidence_count = 0
    medium_confidence_count = 0
    low_confidence_count = 0


# ============================================================
# 21. SAVE ERROR ANALYSIS CSV
# ============================================================

print("\n" + "=" * 70)
print("SAVING ERROR ANALYSIS")
print("=" * 70)


error_df.to_csv(
    ERROR_ANALYSIS_FILE,
    index=False
)

print(
    "\nError analysis saved to:",
    ERROR_ANALYSIS_FILE
)


# ============================================================
# 22. SAVE CONFIDENCE ANALYSIS CSV
# ============================================================

confidence_columns = [
    "text",
    "actual_sentiment",
    "predicted_sentiment",
    "confidence",
    "correct",
    "confidence_status"
]

results_df[confidence_columns].to_csv(
    CONFIDENCE_FILE,
    index=False
)

print(
    "Confidence analysis saved to:",
    CONFIDENCE_FILE
)


# ============================================================
# 23. SAVE SPECIAL CASES
# ============================================================

special_columns = [
    "text",
    "actual_sentiment",
    "predicted_sentiment",
    "confidence",
    "possible_sarcasm",
    "ambiguous_sentiment",
    "correct"
]

results_df[special_columns].to_csv(
    SPECIAL_CASES_FILE,
    index=False
)

print(
    "Special cases saved to:",
    SPECIAL_CASES_FILE
)


# ============================================================
# 24. SAVE FINAL EVALUATION REPORT
# ============================================================

with open(
    RESULT_FILE,
    "w",
    encoding="utf-8"
) as file:

    file.write("=" * 70 + "\n")
    file.write("WEEK 8 - EVALUATION + ERROR ANALYSIS\n")
    file.write("=" * 70 + "\n\n")

    file.write("MODEL EVALUATION\n")
    file.write("-" * 70 + "\n")

    file.write(
        f"Total Dataset Records: {len(df)}\n"
    )

    file.write(
        f"Training Records: {len(X_train)}\n"
    )

    file.write(
        f"Testing Records: {len(X_test)}\n"
    )

    file.write(
        f"Accuracy: {accuracy * 100:.2f}%\n"
    )

    file.write(
        f"Average Confidence: {average_confidence:.3f}\n\n"
    )

    file.write("CLASSIFICATION REPORT\n")
    file.write("-" * 70 + "\n")

    file.write(report)

    file.write("\n\nCONFUSION MATRIX\n")
    file.write("-" * 70 + "\n")

    file.write(
        str(cm)
    )

    file.write("\n\nFALSE POSITIVE ANALYSIS\n")
    file.write("-" * 70 + "\n")

    file.write(
        f"Total False Positives: {len(false_positive_df)}\n"
    )

    file.write("\nFALSE NEGATIVE ANALYSIS\n")
    file.write("-" * 70 + "\n")

    file.write(
        f"Total False Negatives: {len(false_negative_df)}\n"
    )

    file.write("\nSARCASM ANALYSIS\n")
    file.write("-" * 70 + "\n")

    file.write(
        f"Possible Sarcasm Cases: {len(sarcasm_df)}\n"
    )

    file.write("\nAMBIGUOUS SENTIMENT ANALYSIS\n")
    file.write("-" * 70 + "\n")

    file.write(
        f"Ambiguous Cases: {len(ambiguous_df)}\n"
    )

    file.write("\nCONFIDENCE FILTERING\n")
    file.write("-" * 70 + "\n")

    file.write(
        f"Confidence Threshold: {CONFIDENCE_THRESHOLD}\n"
    )

    file.write(
        f"Accepted Predictions: {len(accepted_df)}\n"
    )

    file.write(
        f"Low-Confidence Predictions: {len(low_confidence_df)}\n"
    )

    file.write(
        f"High Confidence (>= 0.80): {high_confidence_count}\n"
    )

    file.write(
        f"Medium Confidence (0.60 - 0.79): {medium_confidence_count}\n"
    )

    file.write(
        f"Low Confidence (< 0.60): {low_confidence_count}\n"
    )

    file.write("\n\nERROR ANALYSIS SUMMARY\n")
    file.write("-" * 70 + "\n")

    file.write(
        "The model was evaluated to identify incorrect predictions, "
        "false positives, false negatives, possible sarcasm, "
        "ambiguous sentiment, and low-confidence predictions.\n"
    )

    file.write(
        "Confidence filtering was applied using a threshold of 0.60. "
        "Predictions below this threshold were marked as LOW_CONFIDENCE "
        "and should be reviewed manually.\n"
    )


# ============================================================
# 25. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("WEEK 8 EVALUATION SUMMARY")
print("=" * 70)

print(
    "\nAccuracy:",
    round(accuracy * 100, 2),
    "%"
)

print(
    "Incorrect Predictions:",
    len(error_df)
)

print(
    "False Positives:",
    len(false_positive_df)
)

print(
    "False Negatives:",
    len(false_negative_df)
)

print(
    "Possible Sarcasm Cases:",
    len(sarcasm_df)
)

print(
    "Ambiguous Sentiment Cases:",
    len(ambiguous_df)
)

print(
    "Low Confidence Cases:",
    len(low_confidence_df)
)

print(
    "\nAverage Confidence:",
    round(average_confidence, 3)
)


# ============================================================
# 26. FINAL OUTPUT FILES
# ============================================================

print("\n" + "=" * 70)
print("OUTPUT FILES CREATED")
print("=" * 70)

print("\n1. error_analysis.csv")
print("   Contains incorrect predictions.")

print("\n2. confidence_analysis.csv")
print("   Contains confidence scores and filtering results.")

print("\n3. special_cases.csv")
print("   Contains sarcasm and ambiguous sentiment cases.")

print("\n4. evaluation_results.txt")
print("   Contains complete Week 8 evaluation report.")


print("\n" + "=" * 70)
print("EVALUATION COMPLETED SUCCESSFULLY!")
print("=" * 70)