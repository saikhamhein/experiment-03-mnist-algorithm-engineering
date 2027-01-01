# Mathematical design and derivation

## Sources and prior influence

Experiment 1 supplied the original side differences, compass interpretation, tent weights, normalization offset, square-root transform and residual-guided expansion. [The historical comparator fits](baselines.py) reconstruct its linear and quadratic baselines. Experiment 2 supplied an automated search benchmark. This work reused the [split](data.py) and the [training and validation protocol](PROTOCOL.md). Prior aggregate scores and published work were known. No previous test images, predictions or mistake lists entered development.

The search covered the following ideas.

* Liu et al., [Handwritten digit recognition: benchmarking of state-of-the-art techniques](https://www.sciencedirect.com/science/article/pii/S0031320303000852) and [Investigation of normalization and feature extraction techniques](https://www.sciencedirect.com/science/article/pii/S0031320303002243). Direction information and shape normalization are serious classical alternatives. Compare changes in representation under a common readout.
* [Berkeley shape-context digit experiments](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/shape/sc_digits.html). Relative arrangements of distant boundary points are informative. Here a fixed set of binned pair products substitutes for explicit matching, which would require stored examples or iterative alignment.
* Arandjelović and Zisserman, [Three things everyone should know to improve object retrieval](https://www.robots.ox.ac.uk/~vgg/publications/2012/Arandjelovic12/arandjelovic12.pdf). Rooting an L1 histogram converts its dot product to a Bhattacharyya similarity. That gives a geometric interpretation to the earlier experiment's square root.
* [OpenCV handwritten OCR example](https://docs.opencv.org/doc/doxygen/html/dd/d3b/tutorial_py_svm_opencv.html). Shear by a second-moment ratio before computing gradients. The sparse grid, fixed center, fractional strength, bounded offset and integer interpolation are specific engineering choices here.
* Liu et al., [Discriminative learning quadratic discriminant function for handwriting recognition](https://pubmed.ncbi.nlm.nih.gov/15384535/) and Blondel et al., [Polynomial networks and factorization machines](https://proceedings.mlr.press/v48/blondel16.html). These motivated explicit comparisons of class subspaces, rank constraints and sparse quadratic dictionaries. The low-rank pilot is a related discriminative energy model, not a replication of either algorithm.
* [Tiny-dnn's LeNet-like example](https://github.com/tiny-dnn/tiny-dnn/wiki/MNIST-Example), [PocketNN](https://arxiv.org/abs/2201.02863) and its [C++ implementation](https://github.com/jaewoosong/pocketnn) informed the emphasis on small convolutional and integer comparisons. None of their trained weights or reported costs were used as measured baselines.
* [On the brittleness of handwritten digit recognition models](https://onlinelibrary.wiley.com/doi/10.5402/2012/834127) motivated looking beyond clean MNIST. The independent test set was [LIBSVM USPS](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass.html#usps), using the test-file identity and label convention in [torchvision](https://github.com/pytorch/vision/blob/main/torchvision/datasets/usps.py).

The contributions of this run are empirical design and integration choices. They include testing how grid shape changes the value of interactions, partial dispersion scaling, staged pruning in standardized coordinates, combining a sparse moment with reduced polynomials, the nine-score integer export and its range analysis, and a common native comparison. No claim of first publication for any operator.

## Materially different starting designs

All candidates were fit and scored on the same split. These are design estimates for the probes, distinct from the exact locked graph accounting in `results/measurements.csv`. Let N = 784 pixels, G = 144 sites, K = 10 classes, d = descriptor length. A linear head has K(d+1) fitted floats and costs 2Kd + 9 scalar operations. Model memory below includes that head. A straightforward implementation can reuse image scratch between stages. Training-time feature matrices are separate.

| Design | Formulation and hypothesis | Likely failure | Inference work and storage | Validation errors |
|---|---|---|---|---:|
| Ink zones | Sum disjoint 2×2 blocks. Classify by occupied positions. | Loses boundary polarity and stroke movement changes many cells. | 588 sums + linear head. d=196, 1,970 floats, 7,880 B, 196 scratch floats. | 382 |
| Ray cavities | On pooled ink I compute four inclusive running maxima R along the axes. Pool min(Rᵢ,Rᵢ₊₁)−I for adjacent ray directions in each interior 2×2 block. Detect enclosed background and open corners. | One isolated stroke can falsely close a region. | O(N) scans and pool + head. d=144, 1,450 floats, 5,800 B, at most five 14×14 maps plus output. | 187 |
| Haar energy | Four corners a,b,c,d of a square give absolute horizontal, vertical and checkerboard contrasts and the sum. Pool and normalize. Intended to retain texture at small cost. | Opposite contrast signs become identical. | O(4G) contrasts and pooling + head. d=144, 1,450 floats, 5,800 B. 4G + 288 + d scratch floats for separable pooling. | 142 |
| Ridge curvature | On pooled ink evaluate 2I(x)−I(x+e)−I(x−e) along four axes, retaining positive and negative parts. Detect stroke centers and valleys. | Double peaks for thick or split strokes. | 588 sums + O(4G) differences and 8-channel pooling + head. d=288, 2,890 floats, 11,560 B. 196+8G+576+d scratch floats. | 94 |
| Directed boundary mass | Split a finite-difference vector into nonnegative contributions to adjacent compass rays. Pool in space and use a local root map. | Aliasing, off-center digits and fragmented strokes. | O(8G) + head. 6×6 has 2,890 floats, 11,560 B and 8G+576+d scratch floats. | 77 |
| Affine canonicalization | Remove a fraction of horizontal shear estimated from global second moments before directed measurements. | Can deform intrinsically diagonal digits, amplify noise or clip endpoints. | O(N) extra work. No fitted warp parameters. A 28×28 scratch image suffices for the dense version. Same 2,890 floats. | 61 at half shear |
| Discriminative class subspaces | Add the squared norm of each class-specific rank-r projection of centered features to a linear score. A broad direction of within-class variation can be rewarded. | Nonconvex fitting, high rank and irregular sparsity. | K[d(1+r)+1] weights. Dense 6×6 rank 8 has 25,930 floats, 103,720 B. Extra O(Krd) work, Kr projection outputs. | 49 |
| Sparse co-occurrence | Add weighted products of distant directional measurements. Share a dictionary or allocate one per class. | Correlated products consume capacity. Per-class lists impede contiguous access. | Shared O(K(d+P)+P), or O(K(d+P)) with KP separate products. Exact sizes and counts below. | 49 for selected integer fit |

The centroid control uses z·μₖ − ‖μₖ‖²/2. This is nearest class mean after dropping a common squared norm. Random stencil controls keep the same compass operator but choose eight distinct pixels from each 4×4 patch and use arbitrary balanced signed sums. Neither control is an untrained digit recognizer. They isolate the benefit of discriminative fitting and a spatial derivative respectively.

## The selected graph

### 1. An exact angular decomposition without angles

Take 4×4 patches on a stride-two grid with the top-left pixel at (1+2i,1+2j), zero-based. Use i=0…11 and j=1…10 in the reduced grid. Let u be the sum of the middle two pixels on the right minus the matching left sum. Let v be bottom minus top. Each costs three additions or subtractions. Write a,b,c,d for the positive parts of u,v,−u,−v and mₐᵦ for min(a,b), cyclically.

The eight votes are

    a − mₐᵦ − m𝒹ₐ,   mₐᵦ,   b − mₐᵦ − mᵦ𝒸,   mᵦ𝒸,
    c − mᵦ𝒸 − m𝒸𝒹,   m𝒸𝒹,   d − m𝒸𝒹 − m𝒹ₐ,   m𝒹ₐ.

For u ≥ v ≥ 0 the only possible nonzeros are u−v and v. Sign swaps and coordinate exchange cover all other sectors. Therefore total vote mass is max(|u|,|v|) ≤ 510 and the cardinal vote equals the previous max(0,u−|v|), with corresponding identities for the other rays. Sharing four minima saves two operations per site under the original count. All eight votes are evaluated, even on blank patches.

### 2. Spatial pooling and the root map

Apply [1,3,3,1] horizontally with stride two to ten sites, yielding four outputs. Apply the same filter vertically to twelve rows padded by one zero at either end, yielding six outputs. Implement each interior tap group as (outer left + outer right) + 3(inner left + inner right). This costs three adds and one multiply. Keeping vertical resolution while discarding the two extreme horizontal cells retains the dynamics of stacked loops and crossings. This is a hypothesis about centered MNIST, not a general image prior.

For bin hᵢ in one of 24 cells, use zᵢ = √(hᵢ / D), D = 4096 + Σh. Interpreting the offset as an extra unobserved mass channel makes the measured channels a partial Hellinger map. It avoids division by zero and downweights near-blank texture. For intuition, a linear response on these channels distinguishes the direction of a stroke entering a zone. A product can distinguish whether a second stroke simultaneously occurs elsewhere. Of 160 selected pairs, 153 join different cells, 138 are at Manhattan distance at least two and only six are pure squares. They use 103 distinct bins in addition to all 192 linear terms.

### 3. Numerical fitting and term selection

Compute fit-set means μᵢ and global centered RMS s. Put rᵢ = std((zᵢ−μᵢ)/s) over the fit set. The selected regression uses

    tᵢ = (zᵢ−μᵢ) / [s (0.2 + rᵢ)^0.5]
    φ(t) = [t, 0.5 tᵢtⱼ for selected pairs, 1]
    L = Σ cross_entropy(φW, y) + 5 ‖W‖²_F.

This partially compensates for location-dependent dispersion without fully amplifying rare border activations. Scaling changes the effective penalty on a monomial. L-BFGS starts at zero and uses up to 100 iterations at each shared budget. For fit residual eₙₖ = softmaxₖ − 1[yₙ=k], the derivative with respect to a new product coefficient is proportional to Σₙ eₙₖ tₙᵢ tₙⱼ. Rank unused unordered pairs including squares by the sum of squared derivatives over classes. Use 0 → 64 → 160 terms and refit jointly. This is a greedy local criterion and has no optimality guarantee.

Fold offsets and scales once. With sᵢ = s(0.2 + rᵢ)^0.5, each learned product coefficient wᵢⱼ contributes c = 0.5 wᵢⱼ/(sᵢsⱼ) to zᵢzⱼ, −cμⱼ to the i linear coefficient, −cμᵢ to the j coefficient and cμᵢμⱼ to the bias. For squares both linear corrections apply. Linear weights themselves give wᵢ/sᵢ and −μᵢwᵢ/sᵢ. Finally subtract the entire digit-9 polynomial from each of digits 0…8. Argmax is unchanged and the tenth logit becomes zero. A nine-score file saves one full output dot product. The training trace still counts all ten columns.

### 4. Integer-only export and proof of range

Each cell mass is at most 510 × 8² = 32,640. Use f = floor(2³⁰/D) once per cell, then j = (hᵢ f + 2¹⁸) >> 19. The table T[j] = round(127 √(j/2048)) supplies a nonnegative integer qᵢ. Since hᵢ ≤ Σh, the largest ratio is at most 32640/36736 and j stays below 2048. The intermediate product plus rounding fits in signed 32 bits. Each product qᵢqⱼ ≤ 16,129 fits in signed 16 bits.

After subtracting the reference logit, convert linear coefficients to units of 1/127 and quadratic coefficients to units of 1/127². Pick a common step large enough for quadratic coefficients to round into signed bytes, also reserving range for linear terms via an integer multiplier up to 256. Choose the smallest integer multiplier M that lets the linear terms fit, here 88. The common positive step cancels from the decision. No dequantization scale is needed at runtime.

    scoreₖ = biasₖ + M Σ Aₖᵢ qᵢ + Σ Bₖₗ qᵢ₍ₗ₎ qⱼ₍ₗ₎
    score₉ = 0

The exporter proves an absolute worst-case bound of 122,637,692 by summing the absolute terms in each class at maximum feature magnitude. This covers partial sums as well as the final score. Ties go to the smallest digit.

| Selected file segment, little endian | Bytes |
|---|---:|
| Nine int32 biases and one int32 multiplier | 40 |
| Nine rows of 192 + 160 signed byte weights | 3,168 |
| Two unsigned byte indices per product | 320 |
| Root lookup table | 2,048 |
| **Total** | **5,576** |

Fixed loop bounds, pooling constants and SIMD masks are executable constants. The selected object adds 3,479 text bytes and 32 read-only constant bytes. The kernel uses a bounded stack, with no heap or external runtime model. The CLI takes trusted packed files only. The alignment requirement for the raw model pointer is four bytes or greater.

### 5. Scalar ledger

| Component | Add or subtract | Multiply | Divide | Compare | Shift | Data lookup | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| 120 gradients and votes | 1,920 | 0 | 0 | 960 | 0 | 0 | 2,880 |
| Horizontal and vertical pooling | 1,664 | 576 | 0 | 0 | 0 | 0 | 2,240 |
| Cell sums, reciprocal and quantized roots | 384 | 192 | 24 | 0 | 192 | 192 | 984 |
| Products, nine dot products, scaling and decision | 3,168 | 3,337 | 0 | 9 | 0 | 0 | 6,514 |
| **Total** | **7,136** | **4,105** | **24** | **969** | **192** | **192** | **12,618** |

Square roots and transcendentals are both zero online. Count a fused multiply-add as two. Bias additions, negations, clipping and final comparisons count. A fixed pair of indices is structural metadata, paid for in bytes. Feature reads at fixed positions are ordinary loads. A table address selected by the input counts as a lookup. The count describes the scalar mathematical graph, excluding SIMD packing, padded lanes, constant zero taps, pointer arithmetic and loop control. Native costs can differ substantially. Neural counts use exactly the same rules with folded normalization, max-pooling fused with rectification, and trailing unconsumed convolution sites discarded.

### 6. Alternate slant-corrected design

For the locked 96-product alternative, sample the 12×12 grid of even coordinates 2…24. Let X,Y be twice the offsets from 13.5. Compute A = Σ IXY and B = 4 + Σ IY². Minimizing Σ I(X−aY)² + 4a² gives a = A/B. Apply half of this fitted shear to each row. At row i the inverse sampling offset in units of 1/32 pixel is round(8A(2i−27)/B), bounded by ±8|2i−27|. Integer linear interpolation uses two neighboring pixels and zero padding. Leave the interpolation factor of 32 in the pooled histograms and multiply the normalization offset by 32. The structure and number of lookups stay fixed.

The full 448-product path was grown on this representation. Rank its pairs by squared coefficient norm in partially standardized coordinates, retain 240, 160, then 96 pairs, and refit after each cut. This tests whether large dictionaries identify useful correlations that greedy growth under a small ceiling would miss. On the attributed graph, moments and resampling add 2,563 operations, including 26 row lookups, 26 rounded divisions and row-offset handling. Only the central 22 columns are interpolated. The alternate model costs 13,548 operations and stores 9 × 289 floats plus 192 index bytes. Its output uses float32. This is one fixed analytic normalization per input with no selection among classifiers.
