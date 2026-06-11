"""Shared pytest fixtures."""

import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(scope="session")
def churn_data():
    from churn.data import load_churn_data

    return load_churn_data()
