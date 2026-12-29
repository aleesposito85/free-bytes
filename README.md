# Free Bytes: lossless, zero-overhead compression of quantized LLM checkpoints

Code, data and paper for *Free Bytes: Lossless, Zero-Overhead Compression of Block Scales and Dead Neurons in Quantized LLM Checkpoints*.

**Code:** https://github.com/aleesposito85/free-bytes · **Paper:** arXiv (link added after announcement) · **Archive:** [DOI 10.5281/zenodo.25737812](https://doi.org/10.5281/zenodo.25737812) (Zenodo, always latest release)

## Results

- **Block scales:** the UE8M0 block scales of MXFP4-style checkpoints carry one to two bits of information per block relative to their row (0.99–1.77 bits). Fixed-width, random-access layouts (v2, v3) remove **4.2–5.0% of expert bytes losslessly** in NemoChonk-Nano/Flash, gpt-oss-120b and DeepSeek-V4-Flash.
- **Dead neurons:** relu² MoE models contain neurons whose down-projection column is all ±0: 2.2% in NemoChonk-Nano and an estimated 16.7% in NemoChonk-Flash-422B (16 experts sampled per layer; up to 76% of an early layer). Dropping their up-projection rows is exact.
- **Speed:** on an NVIDIA V100, a decode-once shared-memory prologue keeps the kernels at the uncompressed register budget. End to end, decode is unchanged within run-to-run noise and mid-prompt prefill is 7–8% faster on a production configuration, with outputs bit-identical to raw MXFP4. In isolation the decode kernels still cost 9–27% (w1) and up to 11% (w2); see the paper, Section 5.3.

## Contents

| Path | Contents |
|---|---|
| `paper/` | LaTeX source, BibTeX, figures (SVG + PNG), figure generator `figures/figs.py` and the scan data it reads |
| `code/patches/opt62-on-opt61.patch` | The squeeze formats, dead-neuron removal and per-format kernels for the [Strata](https://github.com/Niko1221/Strata) engine (`NCX_MXSQ=1/3/4/5`) |
| `code/patches/mxsq-w2cmp-on-opt62.patch` | Experimental down-projection column compaction (mode 6): exact, but slower; see the paper, Section 5.4 |
| `code/tools/scan/` | Range-download and scan tools for safetensors and GGUF checkpoints (scale statistics, squeeze sizes, dead neurons) |
| `code/tools/verify/` | Bit-identity harnesses for the GPU and CPU kernels |
| `code/tools/study/` | Entropy and structure studies |

The tools were written for one machine; paths such as `/opt/...` and `/mnt/...` inside them are examples to adapt.

## Reproducing the figures

```bash
cd paper/figures && python3 figs.py
```

## Licences

- **Code:** MIT (`LICENSE`).
- **Paper text, figures and data:** CC BY 4.0 (`LICENSE-paper.md`).

## Citation

See `CITATION.cff`.
