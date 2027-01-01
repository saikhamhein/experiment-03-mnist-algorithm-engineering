# Experiment 03 · MNIST algorithm engineering

[Draw a digit](https://saikhamhein.github.io/posts/experiment-03-mnist-algorithm-engineering/) · [Reproduce the results](REPRODUCE.md) · [Equations and references](DESIGN.md) · [Research journal](investigation_2027-01-01_20-56.md)

Can a short equation with learned coefficients recognize handwritten digits as accurately as a small convolutional neural network? On the 10,000 official MNIST test images, **`shrink_160_int` classified 9,912 correctly**. The conventional CNN classified 9,903 correctly in its primary run. The 9-image gap is within the uncertainty of the paired comparison.

The integer classifier used **5,576 bytes** of packed data and **12,618 scalar operations** per image. On one Ryzen 9 6900HX core, its median native latency was 0.521 µs versus 9.127 µs for the CNN. That 17.5× ratio is specific to these implementations and this machine. A smaller CNN with a similar operation count was faster at 0.381 µs and reached 97.29% accuracy.

`shrink_160_int` was selected on validation data before testing. A separate candidate, `prunetilt_96`, scored **99.32%** on the test set using partial slant correction and 96 products. Its test performance did not change the selection.

## Run the main experiment

From a fresh clone on Linux x86-64 with Python 3.12, GCC and GNU binutils installed, run the following commands.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-core.txt
python reproduce.py
```

This downloads MNIST, fits the selected equation on the CPU, checks the packed file against its recorded SHA-256 and tests it on the official split. Expect `9912/10000 (99.12%)`, 5,576 bytes and 12,618 operations. The script measures latency on your machine.

To repeat the head-to-head comparison, add the CPU build of PyTorch and run both fits.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
python reproduce.py --compare
```

Use `python reproduce.py --all` for a new 43-model study. See the [reproduction guide](REPRODUCE.md) for the data checks, hardware limits, output paths, [standalone C++ classifier](primary.hpp) and [browser build](demo/build.py). Datasets, generated weights and run outputs stay local.

## Draw a digit

The [interactive comparison](https://saikhamhein.github.io/posts/experiment-03-mnist-algorithm-engineering/) centers the ink and sends the same 28 × 28 grayscale image to `shrink_160_int` and the conventional CNN (`cnn`, seed 17). The preview shows those pixels. Both predictors run locally in WebAssembly. The page reports average time per call, excluding drawing and resizing. The native results below use a different timer and report medians.

## What was built

One fixed expression measures the direction of local ink boundaries, pools evidence into six rows and four columns, compresses 192 directional measurements with a normalized square-root map and adds 160 products of selected pairs. Nine class scores are evaluated relative to the tenth. All pixels, including blank images, take the same path. There is no hidden neural layer, routing, loop until convergence, sample database or fallback model.

The fit learns how to weigh features and which products to include. It uses only the MNIST training partition. Integer evaluation uses fixed-size signed dot products, one reciprocal per spatial cell and a 2 KiB root table. Of 160 products, 138 span at least two cell steps. This makes it economical to represent a relation such as a change in edge direction between the top and bottom of a digit without storing a full quadratic form.

## Main comparison

The table reports seed 17 for stochastic competitors. All latencies are raw byte image to predicted digit, batch one, same host and optimized compiler. Trainable counts precede export. The full replay generates a table (`results/measurements.csv`) that also includes every repeat, operation breakdown, training time, object code, constants, working memory and reference timing.

| Fit | Validation % | Test % | Errors | Trainable | Bytes | Ops | Median µs | P95 µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`shrink_160_int` (selected)** | **99.02** | **99.12** | **88** | **3,530** | **5,576** | **12,618** | **0.521** | **0.531** |
| `shrink_160` (float32) | 98.98 | 99.12 | 88 | 3,530 | 13,028 | 12,201 | 0.431 | 0.451 |
| `prunerect_160_int` | 99.00 | 99.14 | 86 | 3,530 | 5,576 | 12,618 | 0.511 | 0.531 |
| `prunetilt_96` | 99.04 | 99.32 | 68 | 2,890 | 10,596 | 13,548 | 0.691 | 0.712 |
| `tilt_448` | 99.14 | 99.28 | 72 | 6,410 | 23,972 | 20,236 | 0.992 | 1.032 |
| `rect_0` | 98.48 | 98.68 | 132 | 1,930 | 6,948 | 9,161 | 0.330 | 0.350 |
| `previous` (quadratic) | 99.04 | 98.97 | 103 | 7,370 | 31,272 | 22,665 | 0.822 | 0.842 |
| `linear` (previous) | 98.46 | 98.73 | 127 | 2,890 | 11,560 | 13,257 | 0.411 | 0.431 |
| `mlp128` | 97.92 | 97.94 | 206 | 102,026 | 407,080 | 203,401 | 3.516 | 3.667 |
| `cnn` (8/16/32) | 99.04 | 99.03 | 97 | 14,522 | 57,640 | 361,033 | 9.127 | 9.418 |
| `stride14` (parameter match) | 98.88 | 98.82 | 118 | 3,452 | 13,632 | 74,985 | 2.975 | 3.056 |
| `tiny10` (operation match) | 96.82 | 97.29 | 271 | 1,256 | 4,880 | 12,669 | 0.381 | 0.400 |
| `feat96` (float features) | 99.08 | 99.11 | 89 | 19,690 | 77,992 | 44,585 | 0.822 | 0.851 |
| `quantfeat96` (integer features) | 99.12 | 99.18 | 82 | 19,690 | 80,040 | 44,993 | 1.012 | 1.042 |

Both historical files were repacked from the original coefficients. The earlier implementation reported 22,953 and 13,545 operations and 1.12 and 0.76 µs. An algebraically equivalent shared-minimum kernel saves 288 operations in each. The new benchmark times both in the same harness as the new candidates. Against that optimized quadratic baseline the selected model saves 44.3% of scalar work, 82.2% of packed bytes and 36.6% of median time. The optimized earlier linear classifier is **0.110 µs faster** than the selected model and misses 39 additional test digits.

### Targets

* The selected model met 99.0%, fewer than 15,000 operations and less than 16 KiB together. It beat the earlier quadratic on latency and met the predeclared accuracy margin relative to the selected CNN. If faster than both prior fits is required, it missed the linear comparator in the common harness.
* It also met the sub-8 KiB and integer-only stretch goals. Float and integer versions predicted exactly the same 10,000 test labels. The 5× latency goal held against the validation-selected, accuracy-matched CNN on this host. Compared to the neural head on the same integer features the factor was only 1.94×.
* A separate candidate passed 99.2%. No model achieved every stretch target. The best observed test accuracy below 10,000 operations was 98.68%. This is a result of the search conducted here, not a lower bound on digit recognition.

## Experimental controls

The [prospective protocol](PROTOCOL.md) was hashed before fitting. NumPy default_rng(2027) permuted the 60,000 official training cases exactly as in experiment 1. Only the first 55,000 entered fitting. Validation comprised the remaining 5,000. No validation refit, external training data, distillation, pretraining or primary augmentation. The previous aggregate scores and successful operator choices were known, and this is a heavily studied public dataset. Only the training members of the archive were requested before the [model and source lock](freeze.json). The final evaluator verifies hashes before requesting the official test members. The data, compiler, host and timing details are in [reproduction notes](REPRODUCE.md).

Among deployable non-augmented mathematical entries under both budgets the best validation error count was 46. The rule preferred lowest validation median time within three mistakes. In ascending latency, the eligible entries were shrink_160_int (49, 521 ns), shrink_224_int (49, 551 ns), prunetilt_96 (48, 731 ns), lean_160 (48, 752 ns) and slope12 (46, 772 ns). The validation leader without budget constraints had 43 errors. No model or threshold was changed after the official test. Probe-only representations were left out of the test roster.

### Neural comparisons

Each neural pilot used AdamW, batch size 512, cosine decay over 24 epochs, batch normalization and validation checkpointing by accuracy then cross-entropy. Compared hidden widths 96 and 128 on raw pixels, 32 and 34 on pooled images, two learning rates and dropout levels for the lightweight two-convolution model, initial pooling followed by two strided convolutions for tiny10 and tiny12, and 8-channel stride-two filters, max pooling and a 14- or 16-channel second stage for parameter matching. Examined feature MLP widths 16–96 and the exact quantized feature representation. The training histories (`results/nets.jsonl`) retain all settings. CNN denotes two valid 3×3 convolution stages with 8 and 16 channels, 2×2 max pooling and a 32-unit hidden layer. The hybrids replace the entire polynomial classifier with a trained hidden ReLU layer taking the same 192 inputs.

The operation match differs by +0.40% and the parameter match by −2.21%. Both matches were defined against the selected polynomial's training count or deployed graph as appropriate. The matches address different questions. One reuses far fewer weights spatially, while the other spends more arithmetic to exploit weight sharing. A nearby 12-channel operation control reached 97.47% at 13,989 ops. A 16-channel stride control ran in 2.264 µs at 98.65%. The fastest model is sensitive to channel packing and memory access.

| Selected neural family | Test %, seed 17 | Seed 101 | Seed 211 | Mean % |
|---|---:|---:|---:|---:|
| `mlp128` | 97.94 | 97.86 | 97.84 | 97.88 |
| tiny10 | 97.29 | 97.40 | 97.34 | 97.34 |
| stride14 | 98.82 | 98.84 | 98.57 | 98.74 |
| CNN | 99.03 | 99.11 | 99.19 | 99.11 |
| Float feature hybrid | 99.11 | 99.14 | 99.14 | 99.13 |
| Integer feature hybrid | 99.18 | 99.08 | 99.17 | 99.14 |

The primary fit is deterministic. A fresh run regenerated its packed bytes exactly. No seed ensemble or best-seed reporting was used. Comparators had meaningful architecture, optimization and native-kernel tuning, but a larger neural search or vendor-optimized integer CNN could change the ordering. Results apply to these measured implementations.

## Paired evidence

Differences are percentage points, selected integer minus comparator. Wins are images where only the selected fit was correct. Intervals jointly resample test cases via multinomial bootstrap of the discordances, 100,000 draws with seed 2027. The two-sided exact McNemar test conditions on the number of discordant cases. Intervals are conditional on the fits, without adjustment for multiple comparisons, model search, or writer clustering. The paired results (`results/paired.csv`) include all seeds and additional post-freeze ablations.

| Comparator | Wins / losses | Difference | Paired 95% interval | p |
|---|---:|---:|---:|---:|
| Earlier quadratic | 41 / 26 | +0.15 | −0.01 to +0.31 | 0.086 |
| Earlier linear | 63 / 24 | +0.39 | +0.21 to +0.58 | 0.000035 |
| MLP | 155 / 37 | +1.18 | +0.91 to +1.45 | <0.001 |
| CNN | 59 / 50 | +0.09 | −0.12 to +0.29 | 0.444 |
| Parameter match | 82 / 52 | +0.30 | +0.07 to +0.53 | 0.012 |
| Operation match | 220 / 37 | +1.83 | +1.52 to +2.15 | <0.001 |
| Same integer feature hybrid | 23 / 29 | −0.06 | −0.20 to +0.08 | 0.488 |
| Pruned half slant | 23 / 43 | −0.20 | −0.36 to −0.04 | 0.019 |

The data support competitiveness at the preset 0.50-point margin against the CNN. The interval includes zero for the comparison to the old quadratic. The higher observed accuracy of prunetilt_96 over the old quadratic was +0.35 points, 63 wins to 28 losses, interval +0.16 to +0.54. This secondary contrast is exploratory, especially since the model stood out on the test frontier.

## Where the gain came from

1. **Geometry.** The 6×6 directional linear fit made 77 validation errors. Three balanced random stencils made 264, 210 and 215. Pooled ink made 382. Merging opposite directions cut descriptor length in half and raised errors to 103. These comparisons hold the fitting method constant. The random control also removes geometric alignment between the two stencil components.
2. **Normalization.** With the original grid and fitted linear head, no root or normalization gave 100 errors, normalization alone 89, root alone 85 and both 77. The combined 864 scalar operations saved 23 validation errors over the unnormalized fit. These operators interact, so gains cannot simply be added.
3. **Numerical fitting.** On identical 6×4 features, nearest centroid gave 399 validation errors. Discriminative linear fitting gave 76. The partially scaled linear start gave 73, then 69 at 64 products and 51 at 160. The comparison from the ordinary narrow linear fit to the float polynomial adds 3,040 operations and removes 44 test errors. It includes a change in fitting scale. On the same scaled 224-term budget, selected products gave 50 validation errors versus 67, 59 and 64 for random products.
4. **Simplification.** The coarser 6×4 linear graph takes 9,161 operations versus 13,257 for the reimplemented earlier linear expression, with five more test errors. Subtracting the reference score saved 832 operations and 1,668 bytes for the 224-term fit, changing zero test decisions. The ten-score and nine-score medians were 531 and 511 ns. Pruning the 448-product slant model down to 96 reduced operations from 20,236 to 13,548 and median time from 992 to 691 ns. Its four-error test improvement was uncertain (paired p=0.65).
5. **Implementation.** For 160 shared terms, integer export reduced storage by 57.2% versus float32. The integer graph adds 417 operations and took 90 ns longer. A scalar portable build of the selected model took 2,354 ns on validation versus 521 ns with the native build. This 4.52× difference combines SIMD, compiler and layout effects. The 5×5 class-specific fit at 14,625 operations took 1,212 ns, much slower than its operation count alone suggests.

The [design document](DESIGN.md) gives the equations, counts, related work and alternatives. The [intervention journal](investigation_2027-01-01_20-56.md) records the low-rank, geometric and regularization failures, including the short-fit ranking check. The strongest low-cost gains were preserving stroke polarity, root normalization and fitting the coefficients discriminatively. Sparse products supplied the last several tenths of a point. There is no defensible additive percentage attribution to human priors, numerical fitting and implementation.

## Error analysis and transfer

The selected model made 3, 3, 6, 8, 6, 11, 11, 16, 9 and 15 errors for true digits 0 through 9 respectively. Sevens and nines account for 31/88. The 4↔9 pair accounts for 11 mistakes, 2↔7 for nine, and 3↔5 for nine. Tight loops, loose crossings and incomplete strokes are plausible sources of ambiguity. The confusion counts alone cannot establish a handwriting cause. Full matrices and timing rounds are in `results/test.json`.

| Frozen perturbation | Selected % | Pruned slant % | Earlier quadratic % | CNN % | Integer feature hybrid % |
|---|---:|---:|---:|---:|---:|
| Left / right 2 px | 96.73 / 96.46 | 97.23 / 97.12 | 95.08 / 95.43 | 97.36 / 97.08 | 97.49 / 97.37 |
| −10° / +10° | 98.68 / 98.63 | 98.61 / 98.68 | 98.64 / 98.45 | 98.15 / 97.66 | 98.73 / 98.78 |
| Thicker | 98.52 | 98.65 | 98.43 | 97.31 | 98.60 |
| Thinner | 83.85 | 84.92 | 84.97 | 69.93 | 85.50 |
| Gaussian noise, SD 20 | 97.66 | 98.56 | 97.54 | 98.46 | 97.30 |
| Contrast ×0.6 | 98.89 | 99.06 | 98.79 | 96.39 | 99.03 |
| Central 6×6 black patch | 92.19 | 91.52 | 90.50 | 80.94 | 93.00 |
| USPS, 2,007 test digits | 94.62 | 95.07 | 93.77 | 74.44 | 94.47 |

All perturbations were evaluated separately. One step of cross-shaped erosion can erase narrow strokes entirely. Label preservation is an assumption under these distortions. USPS used a single predetermined bilinear 16→20 resize and four-pixel pad, with no retraining. Its scores include sensitivity to that alignment and intensity convention. No perturbation informed training choices. See all shifted results (`results/robustness.csv`).

### Separate augmentation track

For five equally available views per fit image, use the original and four fixed affine variants (seed 73, uniform angles within ±10°, scale 0.92–1.08 and translation within ±1 pixel per axis). Refit the 224-term dictionary with all views. Give tiny12 and stride16 the same views in cycles over 25 epochs. Single seed, exploratory. Clean accuracy changed from 99.10% to 99.05% for the polynomial, 97.47% to 97.58% for tiny12, and 98.65% to 98.74% for stride16. All three clean paired intervals include zero. The augmented polynomial improved the left shift from 96.82% to 97.88% and USPS from 94.87% to 95.76%, but dropped on erosion from 84.04% to 80.15%. No augmented fit entered primary selection.

## Pareto frontiers

The [analysis script](analyze.py) generates `results/frontiers.svg` with accuracy against median latency, packed bytes and scalar operations.

The frontier coordinates (`results/pareto.csv`) use unaugmented primary seeds only. Lower cost and higher measured accuracy define dominance. These are descriptive test frontiers. For example, the second pruned integer fit has the same bytes and operation count as the selected fit, two fewer errors and a 10 ns lower median. That small advantage was unseen at selection and may be noise. The different primary and frontier answers are intentional.

## Discovery cost and limitations

The logged search includes 25 linear screen configurations, nine geometry checks, 16 low-rank runs, 78 shared dictionary checkpoints, 20 class-specific checkpoints and 40 neural fits, including repeats and augmentation. Checkpoints along one growth path share work. The resource log (`results/compute.jsonl`) records 4,348.5 CPU seconds (1.21 CPU-hours) across 25 measured development stages spanning 831.8 seconds. Their wall times sum to 2,217.8 seconds because jobs overlapped. The locked evaluation used another 41.6 CPU seconds. CPU-only, no Colab units or purchased accelerator time. These measurements exclude reading, code authoring, incidental diagnostics, later reporting and the independent 7.2 s wall-time primary replay. Energy and monetary costs were not measured. The timing ledger is a measured subtotal, not complete machine-wide accounting.

Per-fit seconds in the generated measurements file are logged elapsed path times, including feature extraction where inside the timer, shared prerequisite fits for pruning, and validation. The original comparison used historical step times for the two earlier fits. Replays measure their local refits. Precomputed warps and generation of augmented views are in stage totals. Elapsed times under different concurrency are poor proxies for comparative training efficiency.

### Answers to the research questions

1. **Versus automated discovery.** The selected result improves the supplied 96.95% to 99.12% and reduces 92,302 operations to 12,618, about 7.3× fewer. This is a historical comparison using much stronger image priors. No paired significance claim or causal claim about intelligence follows.
2. **Versus neural inference.** Yes at comparable clean accuracy for the tested CNN. The raw-input operation match was quicker but lost 1.83 points. Giving a neural head the engineered features narrowed the latency gap substantially.
3. **Relationships that mattered.** Boundary direction with polarity, local normalization and spatially separated co-occurrences. The unexpectedly strong pruned model also suggests a role for partial shear removal, although the same shear did little for some other fits.
4. **Sources of performance.** Domain knowledge supplied a much more informative input than arbitrary stencils. Numerical fitting turned those measurements into accurate decisions. Export and vectorization reduced cost with essentially stable decisions. The ablations above quantify controlled differences.
5. **Limits.** Erasing a stroke can remove class information from the image itself. Sensitivity to centering, SIMD utilization, scatter in product reads and quantization speed are engineering limits. There is no evidence here of a fundamental 10,000-operation barrier.
6. **Unexpected results.** The smaller linear grid ranked differently after products were introduced. The integer version saved more than half the storage and ran slower. The strongest test fit had just 96 products despite the full model doing better on validation.
7. **Next experiment.** Pre-register a comparison of growing 96 products directly versus pruning to 96 at identical shear and penalty. Use new writer-held-out data, then measure both and an integer CNN on the intended deployment CPU. That would test the two remaining uncertainties most relevant to adoption, generalization of the pruning effect and hardware-specific speed.
