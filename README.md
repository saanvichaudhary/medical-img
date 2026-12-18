# TB detection on chest X-rays: a CLAHE ablation

This project classifies chest X-rays as normal or tuberculosis with a
fine-tuned VGG19. It tests whether contrast enhancement (CLAHE) helps by training
the same model on three versions of the same images:

| Variant | Enhancement |
|---|---|
| `none` | None |
| `fixed` | CLAHE with `clipLimit=2.0` and 8x8 tiles, the usual default |
| `adaptive` | CLAHE with a clip limit chosen per image from its contrast and entropy; well-exposed images are left alone |

The adaptive thresholds are fitted on the training images only.

## Quick start

1. Optional: add `KAGGLE_USERNAME` and `KAGGLE_KEY` as
   [Codespaces secrets](https://github.com/settings/codespaces). The dataset is
   public and downloads without them, but Kaggle may limit anonymous requests.
2. Open the repo in a Codespace. Dependencies install automatically.
3. Run `make smoke`.

`make smoke` downloads 56 images (40 train, 16 test), preprocesses them and trains
for two epochs on CPU. It shows that the pipeline works; its accuracy means nothing.

## Full runs

| Command | What it does |
|---|---|
| `make data` | Downloads all 800 images (about 4.4 GB) and builds the 639/161 split |
| `make preprocess` | Fits the thresholds and builds the three variants |
| `make baseline` | Trains on `none`: 15 head epochs, then 6 fine-tuning epochs |

Train the other variants with `python src/train.py --variant fixed` or
`--variant adaptive`. `python src/train.py --help` lists the other options.

Run full training in Colab with a GPU. Don't install `requirements.txt` there: it
pins the CPU build of TensorFlow. Colab already has everything the code needs:

```
!git clone https://github.com/saanvichaudhary/medical-img
%cd medical-img
!make data preprocess baseline
```

The three full-size variants take much more disk than the download, so a small
Codespace may run out of space.

## The 84.47% baseline

The old notebook's reference result is **84.47% test accuracy** (136 of 161 images).
Don't compare new results with it directly. Re-run `make baseline` and compare the
variants with that instead, because:

- **The test images differ.** The notebook split files in whatever order the disk
  listed them, and that order was not saved. The split now sorts filenames first, so
  it is the same on every machine, but it is not the notebook's split.
- **The fine-tuning rate differs.** The notebook used 1e-4; the default is now 1e-5
  (`--fine-tune-lr`).
- **It was not a final score.** It is the result after epoch 17 of 20. The saved
  output stops during epoch 18.

The split size is fixed at 639 train / 161 test (406 normal and 394 TB in total,
seed 42), and the code stops if it changes.

One caveat applies to every run: as in the original code, the test split is also the
validation set and picks the best head checkpoint, so reported accuracy is slightly
optimistic. A separate validation split would fix this but would change the protocol.

## Layout

```
src/data.py              download and split       -> data/
src/adaptive_clahe.py    the adaptive CLAHE method
src/preprocess.py        build the three variants -> Processed_Dataset/
src/train.py             train and evaluate       -> outputs/, logs/
src/helper_functions.py  TensorBoard callback and plots
notebooks/legacy/        the original Colab notebook, for reference only
```

`Processed_Dataset/` also gets `clahe_thresholds.json` (the fitted thresholds) and
`adaptive_decision_log.csv` (the score and clip limit for every image). Smoke runs
write to separate folders and never overwrite full results. None of these outputs
are committed.

## Credits

- Data: [Chest X-ray Masks and Labels](https://www.kaggle.com/datasets/nikhilpandey360/chest-xray-masks-and-labels)
  (Montgomery and Shenzhen sets)
- Training code ported from [e-HealthcareFaaS](https://github.com/Subramaniam-dot/e-HealthcareFaaS);
  see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
