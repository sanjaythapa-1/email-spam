"""
Email Spam Detector - Flask backend
-----------------------------------

Loads a pre-trained TF-IDF vectorizer and spam classifier from pickle files and
uses them to label a piece of text as "Spam" or "Not Spam".

The model is NOT trained here. It is only loaded and used for prediction.

Run with:  python app.py
Then open: http://127.0.0.1:5000
"""

import os
import pickle
import warnings

import sklearn
from flask import Flask, jsonify, render_template, request

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Build paths from this file's location so the app works no matter which
# directory you launch it from.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CLASSIFIER_PATH = os.path.join(BASE_DIR, "spam_classifier.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "tfidf_vectorizer.pkl")

# ---------------------------------------------------------------------------
# Label mapping (IMPORTANT)
# ---------------------------------------------------------------------------
# The saved model predicts plain numbers, not the words "spam"/"ham":
#     classifier.classes_  ->  [0, 1]
#
# Which number means spam was verified by running known spam and known ham
# messages through the saved model (see README.md, "Label mapping"):
#     known spam messages -> 1
#     known ham  messages -> 0
#
# So SPAM_LABEL is 1. If you ever retrain and your labels flip, or you save a
# model that predicts the strings "spam"/"ham", change this one value, e.g.
#     SPAM_LABEL = 0        or        SPAM_LABEL = "spam"
# Nothing else in this file needs to change.
SPAM_LABEL = 1

# ---------------------------------------------------------------------------
# Batch size limit
# ---------------------------------------------------------------------------
# /predict_batch classifies a list of messages in one request. The cap keeps a
# single request from tying up the server, and matches the "up to 10 at once"
# wording on the Batch Analysis page.
MAX_BATCH_SIZE = 10

# ---------------------------------------------------------------------------
# Load the pickle files ONCE at start-up
# ---------------------------------------------------------------------------
# Loading is slow (the forest holds hundreds of trees), so we do it here at
# import time rather than on every request.


def load_pickle(path, label):
    """Load one pickle file, with friendly errors and a single version notice."""
    if not os.path.exists(path):
        raise SystemExit(
            f"ERROR: could not find {label} at:\n  {path}\n"
            "Make sure both .pkl files sit next to app.py."
        )

    # Capture warnings instead of letting them print. A RandomForest is made of
    # hundreds of trees, and a scikit-learn version mismatch prints one warning
    # PER TREE, which would bury the startup output. We collapse them into one
    # readable line below.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with open(path, "rb") as handle:
            obj = pickle.load(handle)

    trained_with = {
        w.message.original_sklearn_version
        for w in caught
        if type(w.message).__name__ == "InconsistentVersionWarning"
    }
    if trained_with:
        print(
            f"  NOTE: {label} was trained with scikit-learn "
            f"{', '.join(sorted(trained_with))}, but you are running "
            f"{sklearn.__version__}."
        )
        print(
            "        It still loads and predicts, but to silence this and be "
            "safe, install the pinned version:"
        )
        print(
            f"        pip install scikit-learn=={sorted(trained_with)[0]}"
        )

    print(f"  Loaded {label}")
    return obj


print("Starting Email Spam Detector...")

# The TF-IDF vectorizer turns raw text into the 8000 numeric features the
# classifier was trained on. It must be the SAME vectorizer used in training,
# which is why we load it instead of creating a new one.
vectorizer = load_pickle(VECTORIZER_PATH, "tfidf_vectorizer.pkl")

# The trained classifier (a RandomForestClassifier) that does the prediction.
classifier = load_pickle(CLASSIFIER_PATH, "spam_classifier.pkl")

print(f"  Model classes: {list(classifier.classes_)}  (spam label = {SPAM_LABEL})")
print("Ready -> http://127.0.0.1:5000")

app = Flask(__name__)


# ---------------------------------------------------------------------------
# Prediction helper
# ---------------------------------------------------------------------------


def classify_messages(messages):
    """
    Run a list of messages through the model and return one result dict each,
    in the same order as the input:

        [{"prediction": "Spam", "confidence": 0.91}, ...]

    Both routes go through here, so a single message and a batch can never
    disagree about how a piece of text is classified.
    """
    # TF-IDF transform. The vectorizer expects a collection of documents, which
    # is why /predict wraps its single message in a list before calling this.
    # Transforming the whole batch in one call is also what makes /predict_batch
    # cheaper than N separate requests.
    #
    # We do NOT lowercase, strip stopwords or tokenize by hand here. The saved
    # TfidfVectorizer already does all of that internally (lowercase=True,
    # stop_words='english', ngram_range=(1, 3)), exactly as it did during
    # training. Preprocessing here would double up and skew the result.
    vectorized_text = vectorizer.transform(messages)

    labels = classifier.predict(vectorized_text)

    # Optional confidence. RandomForest and LogisticRegression both support
    # predict_proba. The hasattr guard keeps this working if you swap in a model
    # that does not (e.g. LinearSVC), in which case "confidence" is left out.
    probabilities = None
    if hasattr(classifier, "predict_proba"):
        probabilities = classifier.predict_proba(vectorized_text)
        # Find which probability column belongs to the spam class.
        spam_index = list(classifier.classes_).index(SPAM_LABEL)

    results = []
    for row, label in enumerate(labels):
        # Compare against the configured spam label instead of assuming 1.
        is_spam = bool(label == SPAM_LABEL)
        result = {"prediction": "Spam" if is_spam else "Not Spam"}

        if probabilities is not None:
            spam_probability = float(probabilities[row][spam_index])
            # Report confidence in whichever answer we gave.
            confidence = spam_probability if is_spam else 1.0 - spam_probability
            result["confidence"] = round(confidence, 4)

        results.append(result)

    return results


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.route("/")
def home():
    """Serve the MailGuard web page (templates/mailguard.html)."""
    return render_template("mailguard.html")


@app.route("/classic")
def classic():
    """The original single-box page (templates/index.html), kept as it was."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Classify a message as Spam or Not Spam.

    Expects JSON:   {"message": "some text"}
    Returns JSON:   {"prediction": "Spam", "confidence": 0.91}
    On bad input:   {"error": "..."} with status 400
    On failure:     {"error": "..."} with status 500
    """
    # --- 1. Read and validate the incoming JSON -----------------------------
    # silent=True makes Flask return None for malformed JSON instead of raising,
    # so we can send our own clean error message.
    data = request.get_json(silent=True)

    if not isinstance(data, dict) or "message" not in data:
        return jsonify({"error": "Request must be JSON with a 'message' field."}), 400

    message = data["message"]

    if not isinstance(message, str):
        return jsonify({"error": "'message' must be text."}), 400

    # Reject empty / whitespace-only input.
    if not message.strip():
        return jsonify({"error": "Message cannot be empty."}), 400

    # --- 2. Vectorize + predict ---------------------------------------------
    try:
        return jsonify(classify_messages([message])[0]), 200

    except Exception:
        # Log the real traceback to the terminal for debugging, but never send
        # raw Python errors to the browser.
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Could not analyse the message. Please try again."}), 500


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    """
    Classify several messages in one request. Used by the Batch Analysis page.

    Expects JSON:   {"messages": ["text one", "text two"]}
    Returns JSON:   {"results": [{"prediction": "Spam", "confidence": 0.91},
                                 {"prediction": "Not Spam", "confidence": 0.98}],
                     "summary": {"total": 2, "spam": 1, "ham": 1}}

    ``results`` is always the same length as ``messages`` and in the same order,
    so the caller can line result i up with message i.

    On bad input:   {"error": "..."} with status 400
    On failure:     {"error": "..."} with status 500
    """
    # --- 1. Read and validate the incoming JSON -----------------------------
    data = request.get_json(silent=True)

    if not isinstance(data, dict) or "messages" not in data:
        return jsonify({"error": "Request must be JSON with a 'messages' field."}), 400

    messages = data["messages"]

    if not isinstance(messages, list):
        return jsonify({"error": "'messages' must be a list of texts."}), 400

    if not messages:
        return jsonify({"error": "'messages' cannot be empty."}), 400

    if len(messages) > MAX_BATCH_SIZE:
        return (
            jsonify({"error": f"Too many messages. The limit is {MAX_BATCH_SIZE} per request."}),
            400,
        )

    # Validate every item before classifying any of them, and name the offending
    # position so the caller knows which one to fix.
    for index, message in enumerate(messages):
        if not isinstance(message, str):
            return jsonify({"error": f"Message {index + 1} must be text."}), 400
        if not message.strip():
            return jsonify({"error": f"Message {index + 1} cannot be empty."}), 400

    # --- 2. Vectorize + predict ---------------------------------------------
    try:
        results = classify_messages(messages)

        spam_count = sum(1 for r in results if r["prediction"] == "Spam")

        return (
            jsonify(
                {
                    "results": results,
                    "summary": {
                        "total": len(results),
                        "spam": spam_count,
                        "ham": len(results) - spam_count,
                    },
                }
            ),
            200,
        )

    except Exception:
        app.logger.exception("Batch prediction failed")
        return jsonify({"error": "Could not analyse the messages. Please try again."}), 500


if __name__ == "__main__":
    # Local development defaults, overridable from the environment so the same
    # file works when deployed:
    #
    #   FLASK_DEBUG=0            turn off the auto-reloader and the debugger
    #   PORT=8000                listen on a different port
    #   HOST=0.0.0.0             accept connections from other machines
    #
    # debug mode exposes an interactive Python console on errors, so never
    # leave it on for anything reachable from the internet.
    debug = os.environ.get("FLASK_DEBUG", "1") not in ("0", "false", "False")
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))

    app.run(host=host, port=port, debug=debug)
