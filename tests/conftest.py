import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from config import settings  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def dataset_present():
    path = settings.datasets["sales"]
    if not path.exists():
        from data.generate_dataset import generate
        generate(30000, 42).to_csv(path, index=False)
    yield


def load_dev_task(task_id: str) -> dict:
    from evaluation.evaluate import load_tasks
    return next(t for t in load_tasks("dev") if t["id"] == task_id)
