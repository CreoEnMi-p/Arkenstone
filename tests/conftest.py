from pathlib import Path

import pytest

from engine import Catalog

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def catalog():
    return Catalog.load(FIXTURES / "cards.json", FIXTURES / "nobles.json")
