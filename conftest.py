"""
Pytest configuration.

Living at the repository root does two jobs:

1. It puts this directory on ``sys.path``, so ``tests/test_app.py`` can simply
   ``import app`` without any path juggling.
2. It builds the Flask test client once per session. Importing ``app`` unpickles
   a RandomForest with hundreds of trees, which is slow, so we do it once and
   share it across every test.
"""

import warnings

import pytest


@pytest.fixture(scope="session")
def client():
    """A Flask test client wired to the real, fully loaded model."""
    # A model pickled under a different scikit-learn version emits one warning
    # per tree. app.py already collapses those for humans; here we silence them
    # so the test output stays readable.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import app

    app.app.config["TESTING"] = True
    with app.app.test_client() as test_client:
        yield test_client
