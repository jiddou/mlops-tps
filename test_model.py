import numpy as np
from model import train, split


def test_data():
    x, test, y, truth = split()
    assert len(x) + len(test) == 569
    assert x.shape[1] == test.shape[1] == 30
    assert np.isfinite(x).all() and np.isfinite(test).all()
    assert set(y) == set(truth) == {0, 1}


def test_classifier():
    model, scores = train()
    assert min(scores.values()) >= .90
    probabilities = model.predict_proba(split()[1])
    assert probabilities.shape == (114, 2)
    assert np.allclose(probabilities.sum(axis=1), 1)
