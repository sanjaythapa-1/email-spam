"""
End-to-end tests for the Flask app.

These run against the real pickled model, so they double as a check that the
two .pkl files in the repository still load and still classify sensibly.

Run with:  pytest
"""

import pytest

# Messages the model should be confident about. Kept obvious on purpose: these
# tests guard the wiring (vectorizer -> classifier -> JSON), not the model's
# accuracy on hard cases.
SPAM_MESSAGES = [
    "Congratulations! You have won a free prize. Click here to claim now!",
    "URGENT! Your account has been selected for a $1000 cash award. Reply WIN now.",
]

HAM_MESSAGES = [
    "Hey, are we still meeting for lunch tomorrow at noon?",
    "Please find the quarterly report attached and let me know your thoughts.",
]


def test_home_page_renders(client):
    """GET / serves the page with the textarea and the button on it."""
    response = client.get("/")

    assert response.status_code == 200

    html = response.get_data(as_text=True)
    assert '<textarea' in html
    assert 'id="checkBtn"' in html


@pytest.mark.parametrize("message", SPAM_MESSAGES)
def test_spam_is_detected(client, message):
    response = client.post("/predict", json={"message": message})

    assert response.status_code == 200
    assert response.get_json()["prediction"] == "Spam"


@pytest.mark.parametrize("message", HAM_MESSAGES)
def test_ham_is_not_flagged(client, message):
    response = client.post("/predict", json={"message": message})

    assert response.status_code == 200
    assert response.get_json()["prediction"] == "Not Spam"


def test_confidence_is_a_sane_probability(client):
    """Confidence is reported for the answer given, so it is never below 0.5."""
    payload = client.post("/predict", json={"message": SPAM_MESSAGES[0]}).get_json()

    assert "confidence" in payload
    assert 0.5 <= payload["confidence"] <= 1.0


@pytest.mark.parametrize(
    "payload, reason",
    [
        ({"message": ""}, "empty string"),
        ({"message": "   \n\t "}, "whitespace only"),
        ({}, "missing 'message' field"),
        ({"message": 42}, "'message' is not text"),
        ({"msg": "wrong key"}, "wrong field name"),
    ],
)
def test_bad_input_returns_400(client, payload, reason):
    response = client.post("/predict", json=payload)

    assert response.status_code == 400, f"should reject {reason}"
    assert "error" in response.get_json()


def test_malformed_json_returns_400(client):
    """A body that is not JSON at all gets our error, not a Flask crash page."""
    response = client.post(
        "/predict",
        data="this is not json",
        content_type="application/json",
    )

    assert response.status_code == 400
    assert "error" in response.get_json()


def test_get_is_not_allowed_on_predict(client):
    """/predict is POST-only."""
    assert client.get("/predict").status_code == 405
