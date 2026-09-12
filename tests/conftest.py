from __future__ import annotations

import pytest

import connectome


@pytest.fixture(scope="session")
def full() -> connectome.Connectome:
    return connectome.load()
