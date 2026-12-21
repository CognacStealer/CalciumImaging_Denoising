# STAU-Net: calcium imaging denoising

Code, trained weights and results for

> A. Aggarwal, S. Ravva, T. Singh. *STAU-Net: A Spatial-Token Attention U-Net with Multi-Frame Context for Efficient
> Calcium Imaging Denoising.* 9th International Conference on Futuristic Trends in Networks and Computing Technologies
> (FTNCT-09), 2027. To appear in Procedia Computer Science.

STAU-Net is a 0.27 M-parameter self-supervised denoiser for two-photon calcium imaging. It stacks the ten frames around
frame *t* (t−5…t−1, t+1…t+5) as input channels of a two-level 2D U-Net, runs a single-layer LSTM over the spatial
tokens of the bottleneck, uses attention-gated skip connections, and predicts frame *t*. The noisy centre frame is the
training target and is never part of the input, so the network learns the clean signal from noisy data alone.

## Results (one T4 GPU, single seed)

Mean over the three AI4Life-CIDC25 test files (F1–F3); trace measures are means over five DeepCAD-RT noise levels.

| Model | Params (M) | GFLOPs/frame | PSNR (dB) | SSIM | FPS | Trace r | Amplitude ratio |
|---|---|---|---|---|---|---|---|
| Noisy input | – | – | 45.19 | 0.9545 | – | 0.996 | 0.32 |
| DnCNN (2.5D) | 0.56 | 293.2 | 45.16 | 0.9559 | 17.6 | 0.987 | 0.56 |
| DeepCAD-style 3D U-Net (re-implementation) | 1.40 | 294.0 | **53.11** | **0.9929** | 13.1 | 0.997 | 0.97 |
| ViT-UNet (re-implementation) | 4.14 | 175.9 | 51.91 | 0.9914 | 14.9 | 0.997 | 0.80 |
| **STAU-Net** | 0.27 | 46.4 | 50.39 | 0.9903 | **34.2** | 0.923 | 0.29 |
| STAU-Net without attention gates | 0.26 | 45.3 | 51.31 | 0.9899 | 35.6 | 0.998 | 0.79 |

- Over all eight test recordings, STAU-Net is 1.68 dB below the ViT-UNet (95% CI −2.09 to −1.28) and 2.98 dB below the 3D
  model (95% CI −3.93 to −2.03). It is 2.3–2.6× faster.
- STAU-Net keeps event timing (about one frame of error) but attenuates ΔF/F amplitudes. Removing the attention gates
  did not lower PSNR (+0.45 dB, p = 0.32) and restored amplitudes. Removing the LSTM cost 1.18 dB (p = 0.056).
- Official DeepCAD-RT (authors' code): 1.02 M parameters, 27.2 GFLOPs per frame, 8.5 frames per second on a T4 at
  test overlap 0.4. Its default schedule needs about 37 h on a T4. A reduced run stopped after one epoch because the
  ONNX export needs `onnxscript`, and the resulting model gave no valid outputs, so only its cost is reported.
- Neurofinder 00.00 (real GCaMP6s, first 300 frames, zero-shot): once ROIs are in the right orientation, every model
  puts the annotated neurons above background. Agreement with the raw ROI traces is low for all models (r ≤ 0.51).

Every number is in [`results/results.json`](results/results.json): per-file PSNR, SSIM and NRMSE with moving-block
bootstrap 95% CIs, runtimes, trace metrics, paired tests and the Neurofinder ROI check. Figures are in
[`results/figures`](results/figures), and the selected checkpoints are in [`results/weights`](results/weights).

## Protocol

- **Data separation by recording.** Training uses only AI4Life A1, B1, C2 and D2. Testing uses AI4Life F1–F3 against
  the clean F0, five DeepCAD-RT noise levels (−5.52, −2.51, 2.88, 7.31, 12.56 dB; first 1500 frames) and Neurofinder 00.00.
- **Checkpoint selection.** The last 10% of each training recording is held out, with an 11-frame gap. The checkpoint
  with the lowest held-out loss is kept.
- **Sequence ends.** The temporal context is reflect-padded, which never returns the centre frame.
- **Scoring.** Each output and the noisy input are mapped to the clean intensity scale with a least-squares affine fit.
  PSNR, SSIM and NRMSE are computed per frame and averaged.
- **Transients.** Calcium traces are taken from ROIs on the clean movie and scored by Pearson r, peak ΔF/F ratio, event F1
  (median + 3·MAD crossings, ±2 frames) and timing error.

## Reproducing

| File | What it does |
|---|---|
| [`experiments/stau_revision.ipynb`](experiments/stau_revision.ipynb) | Main Kaggle notebook: downloads data from Zenodo, trains all models, evaluates, and writes `results.json` and the figures. Needs GPU T4 and Internet on. |
| [`experiments/stau_official_deepcad.ipynb`](experiments/stau_official_deepcad.ipynb) | Runs the authors' DeepCAD-RT code on the same data with a reduced schedule (2000 patches, 3 epochs). Install `onnxscript` first, or it stops after epoch 1. |
| [`experiments/score_official.py`](experiments/score_official.py) | Scores official DeepCAD-RT outputs with the same metric code; unwraps negative uint16 values. |
| [`experiments/stau_finish.ipynb`](experiments/stau_finish.ipynb) | Loads saved weights and runs cost, 6000-frame timing, Neurofinder and figures without retraining. |
| [`experiments/local_finish.py`](experiments/local_finish.py) | CPU version of the finish step, which streams Neurofinder in chunks. This produced the released Neurofinder numbers. |

Each `.ipynb` has a matching `.py`; the `.py` is the source. `STAU_SMOKE=1 python experiments/stau_revision.py` runs the
whole pipeline on tiny synthetic data on CPU in a few minutes.

The released numbers come from the main notebook (run on Kaggle) plus `local_finish.py`. The Kaggle run stopped at the
6000-frame scalability step: it ran out of RAM while scoring all 6000 frames. The notebook in this repository fixes that
(the step now measures runtime only, with float32 scoring) and also takes DeepCAD-RT from its GitHub source, because the
PyPI `deepcad` 1.3.0 package ships no modules.

## Data

- AI4Life-CIDC25 training and validation: <https://doi.org/10.5281/zenodo.15799507>, <https://doi.org/10.5281/zenodo.15807610>
- DeepCAD-RT synthetic data: <https://doi.org/10.5281/zenodo.6254739>
- Neurofinder 00.00: <https://s3.amazonaws.com/neuro.datasets/challenges/neurofinder/neurofinder.00.00.zip>

## Earlier code

[`legacy/`](legacy) holds the first notebooks, kept for the record. They use a five-frame window that **includes** the
noisy centre frame that is also the training target, so the network can learn to copy its input. Use the notebooks in
`experiments/` instead.
