# Experiment 03 · MNIST digit recognition

[Draw a digit](https://saikhamhein.github.io/posts/experiment-03-mnist-algorithm-engineering/) and compare both models in your browser.

`shrink_160_int` scores handwritten digits using 192 edge measurements and 160 products of selected pairs. It matched the CNN’s accuracy within 0.1 percentage point and ran **17.5× faster** on one Ryzen 9 6900HX core.

| Model | MNIST test accuracy | Packed size | Median time per digit |
|---|---:|---:|---:|
| `shrink_160_int` | 99.12% | 5,576 B | 0.521 µs |
| Conventional CNN (`cnn`, seed 17) | 99.03% | 57,640 B | 9.127 µs |

## Reproduce the integer result

On Linux x86-64 with Python 3.12, GCC and GNU binutils, run from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-core.txt
python reproduce.py
```

Expect **9,912 correct out of 10,000**. Timing varies by machine.

[Full report](REPORT.md) · [Equations](DESIGN.md) · [Reproduce the CNN and full study](REPRODUCE.md)
