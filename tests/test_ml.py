import sys
import os

sys.path.insert(0, os.path.abspath("."))

from train import train_model

def test_model_training():
    model, accuracy = train_model()
    assert model is not None
    assert 0 <= accuracy <= 1