# Research and intervention journal

1 January 2027, UTC+08. Times are approximate. Stage end times and CPU usage are in `results/compute.jsonl`. Decisions through the lock used only the original published benchmarks, prior development materials and the shuffled training partition. Some jobs ran concurrently.

| Time | Observation and intervention |
|---|---|
| 20:56 | Read the experiment brief, previous split, feature, fit, export and kernel code. Found the original expression parameters and a local MNIST archive. Local CPU available, NVIDIA driver unavailable. Chose local CPU only. |
| 20:57 | Searched for gradient feature benchmarks, shape contexts, Hellinger maps, OCR deskew, discriminative quadratic forms, polynomial factorization, integer MNIST and small CNNs. See [design notes](DESIGN.md). Wrote and hashed the [protocol](PROTOCOL.md) before fitting. |
| 20:58 | Started 25 linear probes. Reproduced 77 errors on the earlier descriptor. Compared centroid decisions and L-BFGS regressions. Tracked iteration eight and the final fit for each. |
| 20:59 | Started low-rank class covariance and neural pilots. Full-resolution rank eight worked reasonably well but required far too many coefficients. Pruning projections hurt. A smaller 5×5 linear map improved to 71 errors, so tried moving its saved budget to products. |
| 21:00 | Rank correlation between short and full errors was 0.79 overall and 0.34 within the 15 fits finishing at 90 errors or fewer. No early screen for elimination. Started shared-product paths and a narrow 6×4 spatial alternative. |
| 21:01 | 5×5 with 224 shared products was still at 71 errors. Shifted to digit-specific monomials. The narrow map was better with products despite a worse linear probe. |
| 21:02 | Tested full and half slant correction using a dense pixel moment. On 6×4 with a linear classifier, 76 errors without correction became 72 with full and 64 with half correction. Tried a subsampled moment and quantized interpolation. |
| 21:03 | Individually scaled features helped class-specific products. On 5×5 with 128 per digit this gave 50 errors. Tried intermediate scaling and reduced product gain on shared pairs. Started reusable integer vote and pooling code for all candidates including the prior expressions. |
| 21:04 | Sparse slant estimation with 448 pairs reached 43 errors and exceeded both budgets. Decided to rank its fitted products in standardized units, prune in stages and refit after each reduction. |
| 21:05 | Tested pruning and compared selected products with three random dictionaries. Started hybrid and seed repetitions. Tuned both stride and channel count instead of comparing only to a large dense network. |
| 21:06–21:08 | Tested deleting a common logit and an integer table for the square-root map. Ran a separate affine augmentation trial with shared training views. Including augmentation in primary selection was excluded by protocol. |
| 21:09 | Portable, SIMD and training validation predictions agreed. Shared terms were much faster than indexed products per class. Slant helped cross-entropy even though highly sloped digits still failed. Checked uniform smoothing and fractional shear with the same 160 interaction locations. |
| 21:10–21:11 | Quarter, three-eighths, half, five-eighths, three-quarters and full slant corrections gave 48, 46, 48, 49, 46 and 55 validation errors. A uniform half-pixel blur gave 51. Kept the three-quarter fit on lower cross-entropy for the tie. Added a closer operation match and a hybrid on the exact integer bins. |
| 21:12 | Fastest eligible entry within three mistakes of 46 was the 160-product integer model at 521 ns. Checked both standalone builds and sanitizer build against 6,028 inputs, including extreme and random bytes. |
| 21:13 | Saved [the lock](freeze.json) at 21:13:53. Opened the official test members and scored all frozen programs. USPS and all perturbations were held out until this stage. |
| 21:14 onward | The 96-product slant model had the lowest test error count, contrary to the validation ranking. Kept the preselected primary. Computed paired and robustness summaries. An isolated primary replay first lacked an unused search log expected by the exporter. The replay driver now supplies an empty log for that branch. Verified identical model bytes on a new fit and identical standalone and benchmark predictions on the entire official test. No retuning. |

## What failed and what it ruled out

* The simplest density model missed 382 validation digits. Four directional cavity measurements helped substantially but still missed 187. Unoriented transforms lost the sign of the boundary and failed to match the directed map.
* Compactness by itself did not predict generalization. The 5×5 linear result beat the 6×4 linear result, then lost by 17 errors with 224 products. Increasing the product multiplier to 2 raised its 224-product count to 79 errors. Regularization acts on the coordinates used in fitting.
* Reducing full quadratic forms to one squared projection per class gave 75 errors on 6×6. Eight gave 49 at high cost. With a sparse 6×5 projection budget of 144 nonzeros per class, ranks 1, 2, 4 and 8 gave 69, 71, 62 and 59. A pruned low-rank form also needs support indices.
* Dividing residual correlations by an approximate square root of curvature gave 57 errors at 128 pairs per class. Changing the coordinate scale instead gave 50. These single-path results are exploratory.
* Heavy smoothing or hard normalization did not always help. With 6×4, varying the tent center from 3 to 2 or 4 gave 79 or 77 errors versus 76. Removing normalization gave 88. Penalizing the half-slant fit at 1, 4, 10, 25 and 70 gave 55, 49, 48, 51 and 54 errors.
* Integer lookup did not improve speed on this CPU. The benefit was smaller storage with identical primary test decisions. More pairs also failed to give a monotone improvement. The raw training records (`results/`) retain the unsuccessful choices.

**21:22 verification.** Replayed evaluation and reporting from an isolated copy without fit checkpoints. All 43 models agreed on accuracy, confusion matrices, robustness counts and primary paired statistics. The default again measured 521 ns. The original benchmark files and deployment selection remain unchanged.
