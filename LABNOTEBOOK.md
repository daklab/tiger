# Lab notebook

## Online tool model (v2.0)

The deployed model is `Tiger2D` (`models.py`), trained by `tiger_trainer.py` and stored as a Keras SavedModel in the Hugging Face space (`hugging_face/model`). It takes a row vector $x \in \{0,1\}^{208}$, the concatenation of the one-hot target site ($26 \times 4$: 3 nt of 5' context plus the 23 nt site) and the one-hot guide ($23 \times 4$, left-padded with 3 all-zero positions so it aligns with the target). Non-ACGT positions encode as all zeros. The two sequences are stacked as channels of a $4 \times 26 \times 2$ image, passed through two $4 \times 4$ convolutions (32 filters, ReLU), a $1 \times 2$ max pool, then dense layers of width 128, 32 and 1. The output $\hat y$ is a log-fold-change estimate.

The reported guide score for a guide with $m \in \{0,1,2,3\}$ mismatches to its target is
$s = 1 - \left(1 + \exp(a \, c_m \hat y + b)\right)^{-1}$,
where $c_m$ is a per-mismatch-count calibration slope ($c = (1.018, 0.995, 1.002, 1.007)$) and $(a, b) = (-9.499, 5.693)$ are the scoring parameters (`calibration_params.pkl`, `scoring_params.pkl`).

## Browser port (`web/`)

Goal: host TIGER as a static site (GitHub Pages) with no server, as an alternative to the Hugging Face Streamlit app.

### Model inference

The SavedModel converts to ONNX with `tf2onnx` (opset 17) without changes; the custom Keras layers (`OneHotInputParser`, `AlignOneHotEncoding2D`, `SequenceSequentialWithNonSequenceBypass`) are traced into standard ops (Slice, Reshape, Transpose, Conv, MaxPool, MatMul, Sigmoid). Over 1,975 random guides, ONNX Runtime (CPU) predictions match TensorFlow to $3 \times 10^{-7}$. The browser runs the ONNX model with onnxruntime-web, using the WebGPU backend when available and WebAssembly otherwise. Inputs go through in fixed batches of 2048 rows (zero-padded) so GPU kernels compile once.

### Off-target search

`tiger.py` finds off-targets by 1D convolution of each one-hot reference transcript with each one-hot target site (SAME padding), counting a site as a hit when $23 - \text{matches} \le 3$. Sites may overhang a transcript end, with overhanging positions counted as mismatches. The reference is GENCODE v47 basic protein-coding and lncRNA transcripts (134,613 transcripts, $2.8 \times 10^8$ nt, no Ns).

The browser version uses seed-and-verify, which returns the same hit set. Each 23 nt site has 4 disjoint 5-mer seeds (offsets 0, 6, 12, 18). With at most 3 mismatches, at least one seed matches exactly. A $4^5$-entry lookup table maps 5-mers to (site, seed) pairs. The scan rolls a 5-mer code along each reference transcript and verifies every candidate in full. Each hit is reported only from its first exactly matching seed. The reference is packed into 4 gzipped chunks (`ID<TAB>SEQ` lines, 43 MB total, about 70 Mnt each), and each chunk is streamed and decompressed (`DecompressionStream`) and scanned in its own Web Worker.

### Validation

`tiger.py` (TF 2.15) and the web app (headless Chrome, WebGPU) produced the same tables for two transcripts (EIF3B-201, GAPDH-201, first 800 nt each):

| mode | rows | max abs score difference |
|---|---|---|
| all on-target | 1550 | $8.6 \times 10^{-7}$ |
| titration candidates | 1380 | $5.1 \times 10^{-7}$ |
| top-guide off-targets | 111 (identical hit set and mismatch counts) | $1.4 \times 10^{-7}$ |

The off-target scan of the full reference for 20 guides takes about 1 s once the chunks are cached. The WebAssembly fallback was also checked.

### Deliberate differences from `tiger.py`

- For an off-target site starting at transcript position $p < 3$ (including overhangs, $p \ge -3$), `find_off_targets` always returns `NNN` + the first 23 nt, i.e. the site at $p = 0$, so sites at $p \in \{-3,-2,-1,1,2\}$ are scored with a misaligned target. The web version returns the aligned site with N padding. The mismatch count was already correct.
- Titration candidates list substitutions in A, C, G, T order (Python iterated over a `set`, whose order varies between runs).
- `N` in a user transcript is complemented to `N` (Python raises a `KeyError`).
- CSV downloads do not include the pandas row index.
