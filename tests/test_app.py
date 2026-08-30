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
    """GET / serves the MailGuard page with both input areas on it."""
    response = client.get("/")

    assert response.status_code == 200

    html = response.get_data(as_text=True)
    assert 'id="single-input"' in html, "single message textarea"
    assert 'id="batch-json-input"' in html, "batch message textarea"
    assert "/static/mailguard.css" in html
    assert "/static/mailguard.js" in html


def test_classic_page_still_renders(client):
    """The original single-box page is still reachable at /classic."""
    response = client.get("/classic")

    assert response.status_code == 200

    html = response.get_data(as_text=True)
    assert "<textarea" in html
    assert 'id="checkBtn"' in html


@pytest.mark.parametrize("asset", ["mailguard.css", "mailguard.js"])
def test_mailguard_assets_are_served(client, asset):
    """The page is useless if Flask cannot serve its stylesheet and script."""
    response = client.get(f"/static/{asset}")

    assert response.status_code == 200
    assert response.get_data(as_text=True).strip() != ""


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


# ---------------------------------------------------------------------------
# Batch endpoint
# ---------------------------------------------------------------------------


def test_batch_classifies_every_message_in_order(client):
    """Results line up one-for-one with the messages that were sent."""
    messages = [SPAM_MESSAGES[0], HAM_MESSAGES[0], SPAM_MESSAGES[1], HAM_MESSAGES[1]]

    response = client.post("/predict_batch", json={"messages": messages})

    assert response.status_code == 200

    results = response.get_json()["results"]
    assert len(results) == len(messages)
    assert [r["prediction"] for r in results] == [
        "Spam",
        "Not Spam",
        "Spam",
        "Not Spam",
    ]


def test_batch_summary_counts_match_the_results(client):
    messages = [SPAM_MESSAGES[0], SPAM_MESSAGES[1], HAM_MESSAGES[0]]

    payload = client.post("/predict_batch", json={"messages": messages}).get_json()

    assert payload["summary"] == {"total": 3, "spam": 2, "ham": 1}


def test_batch_agrees_with_single_for_the_same_text(client):
    """A message must not change verdict depending on which route ran it."""
    messages = SPAM_MESSAGES + HAM_MESSAGES

    batch = client.post("/predict_batch", json={"messages": messages}).get_json()["results"]
    singles = [
        client.post("/predict", json={"message": m}).get_json() for m in messages
    ]

    assert batch == singles


def test_batch_of_one_works(client):
    payload = client.post("/predict_batch", json={"messages": [SPAM_MESSAGES[0]]}).get_json()

    assert len(payload["results"]) == 1
    assert payload["summary"]["total"] == 1


def test_batch_confidence_is_a_sane_probability(client):
    results = client.post(
        "/predict_batch", json={"messages": SPAM_MESSAGES + HAM_MESSAGES}
    ).get_json()["results"]

    for result in results:
        assert "confidence" in result
        assert 0.5 <= result["confidence"] <= 1.0


def test_batch_accepts_the_maximum_size(client):
    """The UI offers 10 at once, so 10 must not be rejected."""
    messages = [f"Message number {i} about the meeting agenda." for i in range(10)]

    response = client.post("/predict_batch", json={"messages": messages})

    assert response.status_code == 200
    assert len(response.get_json()["results"]) == 10


def test_batch_rejects_more_than_the_maximum(client):
    messages = [f"Message number {i}." for i in range(11)]

    response = client.post("/predict_batch", json={"messages": messages})

    assert response.status_code == 400
    assert "error" in response.get_json()


@pytest.mark.parametrize(
    "payload, reason",
    [
        ({"messages": []}, "empty list"),
        ({"messages": "not a list"}, "string instead of list"),
        ({"messages": {"a": "b"}}, "object instead of list"),
        ({"messages": ["ok", ""]}, "empty string in the list"),
        ({"messages": ["ok", "   \n\t "]}, "whitespace-only string in the list"),
        ({"messages": ["ok", 42]}, "non-text item in the list"),
        ({"messages": ["ok", None]}, "null item in the list"),
        ({}, "missing 'messages' field"),
        ({"message": "wrong key"}, "single-message key"),
    ],
)
def test_batch_bad_input_returns_400(client, payload, reason):
    response = client.post("/predict_batch", json=payload)

    assert response.status_code == 400, f"should reject {reason}"
    assert "error" in response.get_json()


def test_batch_error_names_the_offending_message(client):
    """Errors point at a position so the caller knows which item to fix."""
    response = client.post("/predict_batch", json={"messages": ["fine", "  "]})

    assert response.status_code == 400
    assert "2" in response.get_json()["error"]


def test_batch_malformed_json_returns_400(client):
    response = client.post(
        "/predict_batch",
        data="this is not json",
        content_type="application/json",
    )

    assert response.status_code == 400
    assert "error" in response.get_json()


def test_get_is_not_allowed_on_predict_batch(client):
    """/predict_batch is POST-only."""
    assert client.get("/predict_batch").status_code == 405
