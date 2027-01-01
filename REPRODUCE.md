# Reproduce Experiment 03

Run these commands from the root of the standalone repository. No previous experiment, credentials, pretrained weights or GPU are required. [reproduce.py](reproduce.py) is the entry point for all three paths.

| Command | What runs | What to check |
|---|---|---|
| `python reproduce.py` | Refit `shrink_160_int` and test the C++ implementations | 49 validation errors, 88 test errors, 5,576 bytes, 12,618 operations |
| `python reproduce.py --compare` | Also train the seed-17 conventional CNN | 48 validation errors, 97 test errors, 57,640 bytes, 361,033 operations |
| `python reproduce.py --all` | Repeat development, selection, freezing, scoring and analysis | 43 packed models, new lock, metrics, paired comparisons and Pareto plots |

## Clean installation

Use Linux x86-64, CPython 3.12, Bash, GCC with C++17 support, and GNU binutils (`size`). The recorded environment used Python 3.12.15 and GCC 16.2.1. The training software uses the CPU. The compact standalone C++ classifier has no Python dependencies.

```sh
git clone https://github.com/saikhamhein/experiment-03-mnist-algorithm-engineering.git
cd experiment-03-mnist-algorithm-engineering
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-core.txt
python reproduce.py
```

The first run downloads [MNIST](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) to `runs/mnist.npz`. The runner checks the archive SHA-256 on every run. Training uses 55,000 examples from the official training partition and holds out 5,000 for validation. The official test partition has 10,000 separate examples.

For the CNN or the full study, add PyTorch. The replay was tested with the CPU wheel. The original study used the same PyTorch version with a CUDA-capable build but ran on the CPU.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
python reproduce.py --compare
```

[requirements.txt](requirements.txt) includes both the core packages and PyTorch if you already use a package index with a suitable build. Do not use Python's `-O` option. The frozen experiment uses assertions for validation.

## What a successful check means

Both short commands fit from scratch in a unique `runs/rebuild-*/` directory. They verify the recorded source files in [freeze.json](freeze.json) before fitting. They then verify every requested packed model byte for byte against its original SHA-256 before reading test images. They leave the verified files in `models/` for the CLI and [browser demo](#browser-demo). Existing files must match before the runner will use them.

* `shrink_160_int` grows a dictionary of 0, 64 and 160 products. `verify.py` checks portable and optimized C++ against an independent integer calculation on 5,000 validation images, four extreme patterns and 1,024 random images. The command also checks rejection of truncated input.
* `cnn` uses seed 17, learning rate 0.009, dropout 0.2 and 24 epochs. Checkpoint selection uses validation accuracy, then cross-entropy. The comparison checks the original 59 wins and 50 losses for `shrink_160_int` against `cnn` on the same test images.
* Each path checks the optimized and portable native predictions on every official test image. The standalone integer executable must agree too. The runner checks the model sizes, operation counts, validation errors and test errors against the report. A failed check returns a nonzero exit status.
* Times are fresh medians on one logical CPU. The script prefers CPU 6 and falls back to an available CPU. CPU load, clock speed, compiler, memory layout and ISA affect timings. A different latency is expected. If reproducing a timing comparison, stop other compute-heavy jobs first.

Floating-point training can depend on the CPU and BLAS implementation even with pinned packages. The driver fixes the original thread counts. A hash failure means that exact fit was not reproduced. Inspect the printed working directory and compare the package versions and machine details with [freeze.json](freeze.json). Do not replace the original hashes.

Optional sanitizer check after either short command, with the GCC address and undefined-behavior sanitizer runtimes installed.

```sh
ASAN_OPTIONS=detect_leaks=0 python verify.py --san
```

## Browser demo

[Draw a digit online](https://saikhamhein.github.io/posts/experiment-03-mnist-algorithm-engineering/) or build the same offline page after `python reproduce.py --compare`.

```sh
python demo/build.py
```

This requires `clang++`, `wasm-ld` and WASI C++ headers. The tested versions used LLVM 23 with Clang's `#embed` support. Set `WASI_SYSROOT` to the directory containing `include/wasm32-wasip1` if it is outside `runs/wasi-sysroot` or `/usr/share/wasi-sysroot`. The builder verifies both packed files, compiles the same C++ classifiers to WebAssembly SIMD and embeds the module in `demo/index.html`. Open that file directly. The page needs no server, API keys or remote scripts. The size next to each classifier counts its weights and tables, excluding code and the page itself.

## Standalone C++17

The default command takes a trusted packed model and reads concatenated raw images on stdin. Use 784 bytes per digit in row-major order, light strokes on black, uint8 range 0–255. Output is one predicted digit per line. A PNG, JPEG or IDX header must not be included.

```sh
mkdir -p runs
g++ -std=c++17 -O3 -march=native -fno-strict-aliasing digit.cpp -o runs/digit
runs/digit models/shrink_160_int.dat < images.u8
```

For a portable build, use `g++ -std=c++17 -O2 -DPORTABLE -fno-strict-aliasing digit.cpp -o runs/portable`. The same header works with the scalar fallback on targets without AVX2. The artifacts use little-endian ordering. The primary model consists entirely of integer data. The executable includes file handling, which is excluded from single-image timing.

For embedded use, take [stroke.hpp](stroke.hpp), [digit.hpp](digit.hpp), [primary.hpp](primary.hpp) and `models/shrink_160_int.dat`. Load the 5,576-byte file once into a 4-byte-aligned or more strongly aligned buffer and call `digit(image, buffer)`. Reserve stack according to your own build. The model is compiled for a particular layout. Only load a known, trusted file with matching indices. The CLI checks size but does not authenticate arbitrary user-supplied models.

To instantiate any frozen alternative directly, include `digit.hpp` for mathematical models or `neural.hpp` for neural models. Use the exact `kernel` and `bytes` from `models/index.json`. For example, the 10,596-byte `models/prunetilt_96.dat` is used by this function.

```cpp
#include "digit.hpp"
int predict_slant(const Byte* image, const void* weights) {
    return shared<6,4,96,8,9>(image, weights);
}
```

The arguments mean six rows, four columns, 96 products, half shear in sixteenths and nine independent scores. The file stores nine contiguous rows of 288 float32 weights, nine float32 biases and 96 pairs of unsigned byte indices. All classifiers return an integer 0–9.

## Full development replay

With both sets of dependencies installed, run the following command from the repository root. Allow tens of minutes on a laptop CPU. The original study overlapped several independent training stages. This command runs the stages sequentially.

```sh
python reproduce.py --all
```

The first line prints the isolated working directory. The runner uses [baselines.py](baselines.py) to reconstruct the two earlier comparators from the 55,000 training images. It repeats the earlier 6 × 6 descriptor and the 0 → 64 → 192 → 448 product path with four OpenBLAS threads. It does not need an earlier checkout or an export from a private repository.

The runner executes the recorded stages of [train.sh](train.sh) after setting up the isolated directory. That file is part of the original hash record and still documents the original workspace layout. Use `reproduce.py` to run it. On hosts without CPU 6, only the isolated copy of `native.py` is adjusted before creating a new lock.

The full replay repeats validation selection and writes its **own** `freeze.json` before official testing. The selection rule uses measured latency within three errors of the best eligible validation score. A different machine can select a different primary even if every weight matches. The runner reports the number of matching packed models against the original manifest and lists any differences. Timings and timestamps make the new manifest itself machine-specific. The root manifest and the reported primary remain unchanged.

The evaluation also downloads the [LIBSVM USPS test split](https://www.csie.ntu.edu.tw/`cjlin/libsvmtools/datasets/multiclass/usps.t.bz2) for the 2,007-image transfer check. To run offline, place `mnist.npz` and `usps.t.bz2` in the root `runs/` directory beforehand. The small checks need only MNIST.

In the printed directory, the following files contain the results.

| Local file | Contents |
|---|---|
| `models/index.json` | Packed layouts, operation counts and kernel names |
| `results/validation.json` | Validation checks, code and stack estimates, timing |
| `results/test.json` | Confusion matrices, paired statistics, shift results and timing rounds |
| `results/measurements.csv`, `results/paired.csv`, `results/robustness.csv` | Comparison tables |
| `results/pareto.csv`, `results/frontiers.svg` | Accuracy against time, bytes and operations |

To retime a completed full run, change to its printed directory and run `python evaluate.py` followed by `python analyze.py`. These commands verify the independent lock and replace that run's evaluation outputs. The short runs intentionally omit the other 41 or 42 fits and cannot be passed to the full evaluator.

## Independent reproduction check

On 1 January 2027, the default command passed on a fresh clone of the public repository. A separate run of `python reproduce.py --compare` used the CPU build of PyTorch 2.16.0. Both fits matched their frozen hashes. On 10,000 test images, `shrink_160_int` made 88 mistakes and `cnn` made 97. The two implementations agreed with their portable counterparts. The standalone integer classifier also passed the sanitizer check.

The complete check started without fitted weights or previous experiment exports. Independent training stages ran in parallel on the original Ryzen 9 6900HX host. Export, validation, selection, freezing, evaluation and analysis followed in order. The `--all` command runs those training stages sequentially. The full check exercised the stages individually, while the two shorter commands were tested end to end.

All 43 packed models matched the SHA-256 values in the original study. The selection rule chose `shrink_160_int` again. The test confusion matrices, paired comparisons, image perturbation results and USPS scores matched. Native medians changed from 0.521 to 0.541 µs for `shrink_160_int` and from 9.127 to 9.778 µs for `cnn`. The main report retains the original measurements. This checks reproducibility on one host. It does not establish bitwise reproducibility across different CPUs.

## Timing and accounting conventions

* One AMD Ryzen 9 6900HX core, logical CPU 6, no simultaneous training during final evaluation. Dynamic clocks and OS scheduling remain enabled. GCC 16.2.1 with `-std=c++17 -O3 -ffast-math -march=native -mprefer-vector-width=256 -mno-red-zone -fno-strict-aliasing -fPIC` for every optimized kernel. The scalar reference uses `-O2 -ffp-contract=off -fno-tree-vectorize -DPORTABLE` with the same ABI flags and no native architecture requirement. See [native.py](native.py).
* [timing.cpp](timing.cpp) calls one native function per image. It includes the call, raw-pixel preprocessing, final comparison and label store. Loading, compilation, Python and weight packing are outside timing. It uses CLOCK_MONOTONIC_RAW without subtracting measurement overhead. There is no vectorization across examples or conditional early termination.
* Validation used 11 interleaved rounds of 2,048 images, both builds, seed 1701. Official timing used 21 rounds of 2,048, seed 188, randomized model order and common random samples per round, 1,024 initial warm-ups per model and 64 warm-ups before each block. Median and P95 summarize 43,008 individual latencies per model. Accuracy covers the full test set once per implementation. The per-round medians remain in `results/test.json`.
* The neural kernels use contiguous output channels, folded batch normalization and first-layer scaling, fused rectification and max pooling, and compiler vectorization. No framework dispatch or general-purpose im2col buffer is timed. A specialized vendor or int8 implementation was not measured. All Pareto points are measured on this host.
* Code size is the sum of object .text sections for a single specialized predictor. Read-only compiler-generated constants appear separately. Stack is GCC -fstack-usage for the inlined kernel, including spills. It is a static peak estimate, excluding the caller, input, packed weights and timer. Each optimized artifact has one reported frame. There is no dynamic inference allocation. This excludes executable loaders, linking overhead and training RAM.
* [budget.py](budget.py) counts the scalar mathematical graph. [export.py](export.py) packs and verifies training scores. [verify.py](verify.py) exercises the selected implementation independently. [analyze.py](analyze.py) checks all official confusion matrices and produces the flat tables, including portable discrepancies, training times and complete paired statistics. The initial validation timings in initial.json and comparison.json predate the final locked build. Only validation.json supplied the final selection timings.

The original discovery subtotal excludes the post-freeze audit, a second timing pass on the original exports and the independent refit documented above.
