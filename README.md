# Casting Defect Classification with PCA and Autoencoders

This project classifies submersible pump impellers as acceptable or defective from inspection images. It compares three ways to represent each image for a k-nearest neighbors classifier (k = 3) — raw pixels, principal component analysis (PCA) and features learned by a dense autoencoder.

On 6,633 images, PCA reduced the input to the classifier from 10,000 values to 100 and improved accuracy in every fold. The autoencoder used the same feature count and made three fewer errors overall than PCA.

## Dataset

This project uses the **300 × 300 training split** of [Casting Product Image Data for Quality Inspection](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product) by [ravirajsinh45](https://www.kaggle.com/ravirajsinh45) on Kaggle. The dataset is listed under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). The repository excludes the images. [Download the data](#download-the-data) before running the experiments.

The two classification scripts assign labels from the folder names. All 6,633 files are JPEGs stored in RGB format.

| Folder | Class | Label | Images |
| --- | --- | ---: | ---: |
| `castingimagedata/ok_front/` | Acceptable | 0 | 2,875 |
| `castingimagedata/def_front/` | Defective | 1 | 3,758 |

All 6,633 files decoded successfully and had distinct SHA-256 hashes. This check detects exact file duplicates. 

The reported scores come from cross-validation within these two folders. The separate test split and the 512 × 512 images are excluded.

## Results

The table summarizes the recorded stratified three-fold cross-validation run. Each fold contained 4,422 training images and 2,211 evaluation images.

| Features for 3-NN | Dimensions | Fold 1 | Fold 2 | Fold 3 | Mean accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw pixels | 10,000 | 96.97% | 97.51% | 96.56% | 97.01% |
| PCA | 100 | 97.65% | 97.78% | 97.33% | 97.59% |
| Autoencoder | 100 | 97.69% | 97.69% | 97.51% | 97.63% |

![Errors across three folds. Raw pixels produced 198 errors, PCA 160 and the autoencoder 157.](results/classification-errors.png)


## How the comparison works

1. **Prepare the images.** Both classification scripts open each image as RGB, resize it to 100 × 100 with torchvision and scale the 8-bit values to [0, 1]. They keep the first channel and flatten it into a 10,000-value vector.
2. **Split the data.** Each script uses `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)` to preserve the class proportions. Each image appears in one evaluation fold.
3. **Build the features.** The baseline uses the flattened vectors directly. PCA subtracts the training mean, fits 100 components on the training fold and projects both splits. The autoencoder learns to reconstruct each input and supplies the 100 values from its bottleneck to the classifier.
4. **Classify and score.** A separate 3-NN model fits each training representation. The scripts print accuracy per fold and the arithmetic mean across folds.

### Autoencoder training

The encoder uses dense layers of widths 1,024 → 512 → 256 → 100. The decoder reverses that sequence and ends with 10,000 sigmoid outputs. The model uses ReLU hidden activations, batch normalization and 20% dropout in selected layers. Each fold starts with a new model trained with Adam (learning rate 0.001), mean squared reconstruction error and batches of 256 images.

Training runs for up to 50 epochs. Early stopping monitors validation loss with a patience of 10 epochs and restores the best weights. The script saves the loss curve and two example reconstructions from the fold with the highest classification accuracy, choosing the later fold on ties.

![Training and validation mean squared reconstruction error for the selected autoencoder fold.](results/autoencoder-loss.png)


## Run the experiments

Use Python 3 in a fresh environment. Install the dependencies for the experiments you plan to run. The original logs do not specify package versions.

```sh
# Raw pixels and PCA
python -m pip install numpy Pillow torch torchvision scikit-learn matplotlib

# Additional dependency for the autoencoder
python -m pip install tensorflow

# Optional desktop image preview
python -m pip install opencv-python
```

### Download the data

Run the following commands from the project root. If `castingimagedata/` already contains both classes with the expected counts, you can [run the experiments](#run-from-the-source-directory) directly.

**Option 1 — Download with KaggleHub**

```sh
python -m pip install kagglehub
python download_data.py
```

[download_data.py](download_data.py) asks KaggleHub for the latest dataset version, then copies only the JPEGs from `casting_data/casting_data/train/` into the layout below. KaggleHub keeps its own download cache. If Kaggle prompts for authentication, follow the [KaggleHub sign-in instructions](https://github.com/Kaggle/kagglehub#authenticate). Keep credentials outside the repository.

**Option 2 — Use a downloaded ZIP**

Open the [Kaggle dataset page](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product), select **Download → Download dataset as zip** and keep the archive intact. Replace the example path with your ZIP location. This option uses only the Python standard library.

```sh
python download_data.py --archive "/path/to/archive.zip"
```

Both options check the class counts before installing the images. If the destination already exists, the script skips a complete setup or stops with a message if the counts differ. It leaves existing files untouched.

For manual setup, copy `ok_front/` and `def_front/` from `casting_data/casting_data/train/` directly into `castingimagedata/`. The scripts expect no intermediate `train/` folder.

```text
casting-defect-classification/
├── download_data.py         # Prepare the training split from KaggleHub or ZIP
├── castingimagedata/        # Local input images
│   ├── ok_front/            # 2,875 JPEG files
│   └── def_front/           # 3,758 JPEG files
├── src/
│   ├── Q3.1.py              # Optional OpenCV preview
│   ├── Q3.2.py              # Raw pixel and PCA experiments
│   └── Q3.4.py              # Autoencoder experiment
├── results/                 # Recorded logs and figures
├── .gitignore               # Exclude data, credentials and generated previews
└── README.md
```

### Run from the source directory

The scripts resolve `../castingimagedata/` relative to the working directory. Start at the project root and run each experiment independently.

```sh
cd src
python Q3.2.py
python Q3.4.py
```

The scripts print scores and write PNG files to `src/`, leaving the archived results unchanged. Close each Matplotlib window to continue, or set `MPLBACKEND=Agg` for a non-interactive run. The autoencoder script checks for a GPU and enables memory growth on the first one if available.

The autoencoder script expects the training pixels in every fold to span nearly the full intensity range. If it prints a normalization warning, check the inputs before using the scores. The warning branch does not assign fresh training and evaluation arrays.

For a desktop preview, run `python Q3.1.py` from `src/`. It samples six images per class. Press **Esc** to close the window and save the grid.

| Label convention | Acceptable (`ok_front`) | Defective (`def_front`) |
| --- | ---: | ---: |
| Both classification scripts | 0 | 1 |
| Preview grid only | 1 | 0 |

The preview labels are used only to draw the grid. Both classifiers derive their own labels from the folder names.

## Further reading

- Jonathon Shlens, [A Tutorial on Principal Component Analysis](https://arxiv.org/abs/1404.1100).
- G. E. Hinton and R. R. Salakhutdinov, [Reducing the Dimensionality of Data with Neural Networks](https://doi.org/10.1126/science.1127647).
- T. M. Cover and P. E. Hart, [Nearest Neighbor Pattern Classification](https://doi.org/10.1109/TIT.1967.1053964).
