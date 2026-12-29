"""Exercise B — detect exact duplicate leakage.

Run it, from python/:  uv run python -m exercises.ex_b_leakage
Check your work, from python/ (the test imports this file):

    CHECK=exercises uv run pytest tests/test_solutions.py -k leakage -v
"""


def overlapping_ids(train_ids, test_ids):
    """Return sorted string IDs present in both collections."""
    # TODO(you): compare sets, not row positions.
    raise NotImplementedError("ex_b_leakage.py: overlapping_ids is not written yet")


if __name__ == "__main__":
    train = ["doc-01", "doc-02", "doc-03", "doc-04"]
    test = ["doc-05", "doc-02", "doc-06"]
    print(overlapping_ids(train, test))
