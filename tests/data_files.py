from pathlib import Path

import pytest


def provided_file(suffix: str) -> Path:
    """Return the provided data file, or skip when it is not in the checkout.

    The assignment data is not distributed with this repository, so tests that
    need it skip instead of failing on a fresh clone.
    """
    path = next(Path('.').glob('*' + suffix), None)
    if path is None:
        pytest.skip(f"provided data file *{suffix} is not in this checkout")
    return path
