"""The development path requests only the two training members of the NPZ."""
from pathlib import Path
import os
import numpy as np

OLD = Path(os.environ.get('MNIST_PREVIOUS','../algorithm_intelligence/mnist_expression'))
N = 55000
SEEDS = (17, 101, 211)

def data():
    path = OLD/'data/mnist.npz'
    if not path.exists():
        path=Path('runs/mnist.npz')
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        import hashlib, urllib.request
        raw = urllib.request.urlopen('https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz', timeout=90).read()
        assert hashlib.sha256(raw).hexdigest() == '731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1'
        path.write_bytes(raw)
    return path

def train():
    with np.load(data()) as f:
        idx = np.random.default_rng(2027).permutation(60000)
        return f['x_train'][idx], f['y_train'][idx].astype(np.int64)
