import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(scope="session", autouse=True)
def _close_qdrant():
    yield
    from app.vectorstore import close_client
    close_client()
