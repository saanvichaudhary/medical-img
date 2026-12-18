# Selective TB screening on chest X-rays

A VGG19 classifier for tuberculosis on chest X-rays that can decline to answer. The
project tests three things:

1. **Adaptive CLAHE:** does choosing the contrast enhancement per image help?
2. **SimAM:** does parameter-free attention help?
3. **Abstention:** if the model refers its least certain images to a person, does the
   rest reach the WHO target for TB triage (sensitivity >= 90%, specificity >= 70%)?

This is research code, not a medical device.

## Results

Means over three seeds, with 95% bootstrap intervals.

| Experiment | CLAHE | SimAM | Test images | Accuracy | AUROC |
|---|---|---|---|---|---|
| E0 | none | no | 120 | 83.6 [77.8–88.9] | 0.926 [0.879–0.964] |
| E1 | fixed | no | 120 | 81.9 [76.4–87.5] | 0.913 [0.864–0.955] |
| E2 | adaptive | no | 120 | 81.7 [75.3–87.5] | 0.914 [0.861–0.958] |
| E3 | adaptive | yes | 120 | 82.8 [76.7–88.6] | 0.917 [0.868–0.961] |
| E3b | none | yes | 120 | 83.9 [77.8–89.5] | 0.923 [0.874–0.963] |
| E6a | none | yes | 138, train Shenzhen, test Montgomery | 75.8 [70.5–81.2] | 0.848 [0.790–0.901] |
| E6b | none | yes | 662, train Montgomery, test Shenzhen | 70.7 [68.3–73.0] | 0.765 [0.737–0.790] |

- **CLAHE and SimAM:** no difference from E0 is statistically detectable on 120 images.
- **New hospital:** accuracy drops clearly when the test hospital was not in training.
- **Abstention:** ranking images by uncertainty beats random referral in every
  experiment. Ranking by whether the model looked at the lungs mostly does not.

Full tables are in [results/tables](results/tables).

## Quick start

Open the repo in a Codespace; dependencies install automatically. These commands use
the committed results and need no images or GPU:

| Command | What it does |
|---|---|
| `make tables` | Rebuilds every table in `results/tables/` |
| `make figures` | Draws the CLAHE figure, `figures/fig2_q.png` |
| `make status` | Shows which experiments are done |

## Reading-queue app

**Research prototype. Not a medical device. Does not diagnose.**

`make app` starts a web page on port 8000 that puts a queue of X-rays in reading order:
likely TB first, then cases the model is unsure about. The doctor can override any case.

- **Queue** replays the saved results of a run. It needs no images or weights. If
  `variants/none/` exists, or `TB_IMAGE_DIR` points to the dataset's `CXR_png` folder,
  the X-rays are shown.
  The threshold sets which cases are flagged, not their order. The impact number can be
  recalculated for a lower share of TB, since the saved sets hold far more TB than
  clinics usually see.
- **Live** scores one uploaded X-ray. It needs trained weights at
  `weights/E0_none_s0/best.weights.h5`, or set `TB_WEIGHTS` to another run's file inside
  a folder named after the run. Uploads stay in memory and are never saved.
- **Sites** shows, for each hospital, how the threshold trades cases checked against
  errors.

The sorting rule is one function in `app/backend/rules.py`. `make test` runs the tests.
The app has no login, so do not expose it publicly or upload patient data.

## Training

Train in Colab with a GPU, using [notebooks/colab_driver.py](notebooks/colab_driver.py).
Don't install `requirements.txt` there: it pins the CPU build of TensorFlow.

The same steps are `make prep` and `make train EXP=E0_none`. `make prep` needs over
20 GB of free disk while it unpacks the dataset, which is more than a small Codespace
has. Finished experiments are skipped unless you pass `--force` to
`python -m scripts.run_phase1 train`.

The dataset is public. If Kaggle limits anonymous downloads, set `KAGGLE_USERNAME` and
`KAGGLE_KEY` as [Codespaces secrets](https://github.com/settings/codespaces).

## Data split

`configs/split_manifest.json` fixes the split: 70/15/15 train, validation and test,
balanced by hospital and diagnosis, seed 42. Checkpoints and thresholds are chosen on
validation, never on test. Don't re-split: existing results would stop being comparable.

## Layout

```
app/        reading-queue web app
tb/         model, training, adaptive CLAHE, SimAM, uncertainty and abstention
scripts/    data preparation, tables, figures, external evaluation
configs/    one JSON file per run, plus the split manifest
results/    metrics and predictions per run, tables/, clahe/
figures/    metrics behind the figures
notebooks/  Colab driver
```

Run modules from the repo root, for example
`python -m tb.train --config configs/E0_none_s0.json`.

## Not in the repo

- **Trained weights.** `tb.phase3_infer` and `scripts.external_eval` need each run's
  `best.weights.h5`.
- **Resized lung masks.** `tb.phase3_infer` reads them from `variants/masks/`, and no
  script here creates that folder. Without them the lung-overlap columns are empty.

## Data sources

- [Chest X-ray Masks and Labels](https://www.kaggle.com/datasets/nikhilpandey360/chest-xray-masks-and-labels):
  800 images from Montgomery and Shenzhen
- [TB Chest X-ray Dataset](https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset):
  external evaluation
