# Email Spam Detector

[![CI](https://github.com/sanjaythapa-1/email-spam/actions/workflows/ci.yml/badge.svg)](https://github.com/sanjaythapa-1/email-spam/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A small Flask web app that classifies an email or SMS message as **Spam** or
**Not Spam** using an already-trained scikit-learn model. Paste a message, press
a button, get an answer with a confidence score.

No training happens at runtime — the app loads two pickle files and calls
`predict()`.

## Quick start

```bash
git clone https://github.com/sanjaythapa-1/email-spam.git
cd email-spam

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
python app.py
```

Then open <http://127.0.0.1:5000>.

## Try it

| Paste this | Expected |
|---|---|
| `Congratulations! You have won a free prize. Click here to claim now!` | ⚠ Spam Detected |
| `Hey, are we still meeting for lunch tomorrow at noon?` | ✓ Not Spam |

On **Batch Analysis**, paste a JSON array instead and get a verdict per message:

```json
["Free prize!! Click here now to claim...", "Hi team, attaching the agenda for tomorrow..."]
```

Or call the API directly:

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"message": "You have won a free prize!"}'
```

```json
{ "prediction": "Spam", "confidence": 0.9993 }
```

## Pages

| Route | Page |
|---|---|
| `/` | **MailGuard** — the current UI. A home screen leading to *Single Message* and *Batch Analysis*. |
| `/classic` | The original single-textarea page, kept as it was. |

Both pages call the same model through the API below, so they always agree.

## API

### `POST /predict`

Classify one message.

**Request**

```json
{ "message": "text to classify" }
```

**Responses**

| Status | Body |
|---|---|
| `200` | `{"prediction": "Spam" \| "Not Spam", "confidence": 0.0-1.0}` |
| `400` | `{"error": "..."}` — missing, empty, non-text or malformed input |
| `500` | `{"error": "..."}` — prediction failed; the traceback stays in the server log |

`confidence` is the model's confidence in the answer it gave, so it is always
≥ 0.5.

### `POST /predict_batch`

Classify up to **10** messages in one request. Every message is vectorized in a
single `transform`, so this is cheaper than N calls to `/predict` — and it goes
through the same helper, so a message never changes verdict depending on which
route ran it.

**Request**

```json
{ "messages": ["first email", "second email"] }
```

**Responses**

| Status | Body |
|---|---|
| `200` | `{"results": [...], "summary": {"total": 2, "spam": 1, "ham": 1}}` |
| `400` | `{"error": "..."}` — not a list, empty list, empty/non-text item, more than 10, or malformed input |
| `500` | `{"error": "..."}` — prediction failed |

`results` is always the same length as `messages` and in the same order, so
result *i* belongs to message *i*. Each entry has the same shape `/predict`
returns. Errors about a specific item name its position, e.g.
`"Message 2 cannot be empty."`

```bash
curl -X POST http://127.0.0.1:5000/predict_batch \
  -H "Content-Type: application/json" \
  -d '{"messages": ["You have won a free prize!", "Lunch at noon tomorrow?"]}'
```

```json
{
  "results": [
    { "prediction": "Spam", "confidence": 0.9993 },
    { "prediction": "Not Spam", "confidence": 0.9987 }
  ],
  "summary": { "total": 2, "spam": 1, "ham": 1 }
}
```

The batch limit lives in one place, `MAX_BATCH_SIZE` in `app.py`.

## Configuration

`app.py` reads these environment variables, all optional:

| Variable | Default | Purpose |
|---|---|---|
| `HOST` | `127.0.0.1` | Set to `0.0.0.0` to accept connections from other machines. |
| `PORT` | `5000` | Port to listen on. |
| `FLASK_DEBUG` | `1` | Set to `0` to turn off the auto-reloader and the interactive debugger. |

> Debug mode exposes an interactive Python console on errors. Always run with
> `FLASK_DEBUG=0` for anything reachable from the internet.

## Project structure

```
.
├── app.py                     # Flask backend: loads the pickles, serves the pages, exposes /predict and /predict_batch
├── build_dataset.py           # Merges the three source CSVs into one training set
├── spam_classifier.pkl        # Trained classifier
├── tfidf_vectorizer.pkl       # Trained TfidfVectorizer (8000 features)
├── templates/mailguard.html   # MailGuard page served at /
├── static/mailguard.css       # MailGuard styling
├── static/mailguard.js        # Single + batch flows: calls the API, renders the results
├── templates/index.html       # The original page, served at /classic
├── static/style.css           # Styling for the original page
├── static/script.js           # Reads the textarea, calls /predict, shows the result
├── tests/test_app.py          # End-to-end tests against the real model
├── requirements.txt           # Runtime dependencies
├── requirements-dev.txt       # Runtime + pandas + pytest
├── email-1.csv                # Source dataset (master schema)
├── spam_email_dataset.csv     # Source dataset
├── spam_ham_dataset.csv       # Source dataset
└── final_email_dataset.csv    # Generated by build_dataset.py: 8,100 rows, Category,Message
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests run against the real pickled model, so a passing run also proves the
committed `.pkl` files still load and still classify correctly. They run on
every push via [GitHub Actions](.github/workflows/ci.yml).

## Building the merged dataset

`build_dataset.py` combines the three CSVs in this folder into
`final_email_dataset.csv`, using `email-1.csv` as the master schema:

```bash
pip install -r requirements-dev.txt   # build_dataset.py needs pandas
python build_dataset.py
```

| Source | Rows in | Unique rows kept |
|---|---|---|
| `email-1.csv` (master) | 5,573 | 5,156 |
| `spam_email_dataset.csv` | 1,500 | 12 |
| `spam_ham_dataset.csv` | 5,171 | 2,932 |

The output keeps the master's exact schema — columns `Category,Message` in that
order, with labels spelled `ham` / `spam`. The script verifies this before it
writes anything and refuses to save if any check fails.

Two things worth knowing about the source data:

- `spam_email_dataset.csv` is **cp1252**, not UTF-8, and holds only **20 unique
  bodies** repeated ~75× each. Concatenating it as-is would add ~1,480
  near-identical rows and skew TF-IDF badly, so it is de-duplicated first.
- `email-1.csv` ends with a stray `{"mode":"full","isActive":false}` line that
  parses as a row with a bogus label. It is dropped as an invalid record.

Note that `spam_classifier.pkl` was **not** trained on this merged file — it is
the pre-existing model. Retraining on `final_email_dataset.csv` is a separate
step and would replace both pickles.

## Notes on the saved model

**Label mapping.** The classifier predicts numbers, not words
(`classes_ = [0, 1]`). Running known spam and known ham messages through the
saved model showed:

| Prediction | Meaning |
|---|---|
| `1` | Spam |
| `0` | Not Spam (ham) |

This is set in `app.py` as `SPAM_LABEL = 1`. If you retrain and the labels
flip, change that one constant — nothing else needs to change.

**Preprocessing.** The saved `TfidfVectorizer` already lowercases, removes
English stopwords and builds 1–3 word n-grams internally. So `app.py` passes
the raw text straight to `transform([message])` — cleaning the text by hand
first would not match how the model was trained.

**scikit-learn version.** The pickles were saved with **scikit-learn 1.6.1**.
Loading them under a newer version works but prints an
`InconsistentVersionWarning` and is not guaranteed to behave identically, so
`requirements.txt` pins `scikit-learn==1.6.1`. `app.py` also detects a mismatch
and prints a single short notice at startup instead of one warning per tree in
the forest.

## License

[MIT](LICENSE)
