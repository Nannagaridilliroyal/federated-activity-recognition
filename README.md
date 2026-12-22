# Federated activity recognition when users contribute unequal data

**Authors:** Nannagari Dilli and Sairohith Padamatinti

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25541067.svg)](https://doi.org/10.5281/zenodo.25541067)

In federated learning, users train a shared model without sending their photos anywhere. This project asks what happens when some users contribute far fewer images than others, and whether changing how the server averages the models helps them.

Each driver in the State Farm Distracted Driver dataset is one user. The model recognises ten activities, such as texting, drinking or safe driving, from a photo of the driver.

## What is compared

| Method | Data per driver | Server averaging weight |
|---|---|---|
| Centralised (reference) | unequal, pooled on one machine | not used |
| FedAvg, equal data | 150 images each | equal |
| FedAvg, unequal data | 20 to 484 images | proportional to the number of images |
| Tempered weights | same as above | proportional to the square root |
| Uniform weights | same as above | the same for every driver |
| FedProx | same as above | proportional, with a penalty for drifting from the global model |

Every method uses the same total number of training images. Each one is run with a **custom CNN** trained from scratch and with a **ResNet18** pretrained on ImageNet, over two random seeds.

## Results

Accuracy in percent, mean ± standard deviation over two random seeds. "Unseen drivers" are the five test drivers. "Low" and "high contributors" are the thirds of the training drivers with the least and the most data in the unequal setting, measured on their held-out photos.

**ResNet18, pretrained on ImageNet**

| Method | Unseen drivers | Low contributors | High contributors | Worst driver |
|---|---|---|---|---|
| Centralised (reference) | 85.4 ± 2.4 | 96.5 ± 1.1 | 99.1 ± 0.4 | 92.5 ± 1.8 |
| Equal data, FedAvg | 88.8 ± 0.4 | 96.5 ± 1.4 | 95.5 ± 0.4 | 91.9 ± 0.9 |
| Unequal data, FedAvg | 85.7 ± 1.3 | 79.1 ± 1.8 | 97.6 ± 0.1 | 64.9 ± 9.0 |
| Unequal, tempered weights | 85.2 ± 2.4 | 86.0 ± 2.3 | 97.4 ± 0.7 | 76.2 ± 7.1 |
| Unequal, uniform weights | 86.0 ± 2.9 | 90.8 ± 0.7 | 96.2 ± 1.2 | 83.1 ± 0.9 |
| Unequal, FedProx | 85.2 ± 0.5 | 77.3 ± 0.1 | 97.6 ± 0.1 | 62.8 ± 8.4 |

**Custom CNN, trained from scratch**

| Method | Unseen drivers | Low contributors | High contributors | Worst driver |
|---|---|---|---|---|
| Centralised (reference) | 72.7 ± 5.0 | 82.7 ± 8.6 | 96.3 ± 1.2 | 56.9 ± 30.9 |
| Equal data, FedAvg | 29.7 ± 0.9 | 25.9 ± 2.9 | 24.4 ± 9.7 | 10.6 ± 0.9 |
| Unequal data, FedAvg | 30.7 ± 5.7 | 30.2 ± 5.7 | 36.5 ± 7.7 | 8.1 ± 4.4 |
| Unequal, tempered weights | 31.1 ± 3.4 | 32.9 ± 6.5 | 32.4 ± 9.0 | 8.1 ± 6.2 |
| Unequal, uniform weights | 30.7 ± 6.6 | 25.6 ± 2.0 | 24.6 ± 9.1 | 5.6 ± 2.7 |
| Unequal, FedProx | 31.7 ± 3.9 | 30.6 ± 5.2 | 36.0 ± 6.2 | 7.5 ± 1.8 |

![Accuracy of all methods on unseen drivers](outputs/figures/method_comparison.png)

![Accuracy of low and high contributors](outputs/figures/low_vs_high_contributors.png)

What the results show:

- With ResNet18, unequal data mainly hurt the drivers who contributed little. Under FedAvg their accuracy was 18.5 points below that of high contributors, while with equal data there was almost no gap.
- Uniform weights reduced that gap to 5.5 points and tempered weights to 11.4 points, with no clear change on unseen drivers. FedProx did not reduce it.
- Transfer learning beat the custom CNN in every setting.
- The custom CNN reached only about 30% in the federated settings, compared with 72.7% when trained centrally. Its training loss was still falling after 30 rounds, so it had not finished learning. Its differences between federated methods are smaller than the variation between seeds and should not be interpreted.
- Two seeds and five test drivers are few, so small differences may be chance.

All tables are in `outputs/results/` and all figures in `outputs/figures/`. The confusion matrices, ROC curves and training curves show the first seed.

## Dataset

[State Farm Distracted Driver Detection](https://www.kaggle.com/c/state-farm-distracted-driver-detection) on Kaggle: 22,424 labelled colour photos, 10 classes. The images are not in this repository. See [data/README.md](data/README.md).

## Run it on Kaggle (recommended)

1. Accept the competition rules on Kaggle.
2. Create a notebook, choose *File > Import Notebook* and upload `notebooks/fedact_kaggle.ipynb`.
3. Use *Add Input* to add the competition data. Choose a GPU and turn Internet on.
4. Choose *Save Version*, then *Save & Run All*.
5. Download `fedact_outputs.zip` from the Output tab and unzip it in the root of this repository.

The notebook contains all the code, so it needs no other files.

## Run it on Google Colab

Open `notebooks/fedact_colab.ipynb` in Colab, pick a T4 GPU and run all cells. It asks for your own Kaggle API token to download the dataset.

## Run it on your computer

Python 3.10 or newer is required, and a GPU is strongly recommended.

```bash
pip install -r requirements.txt
export PYTHONPATH=src            # Windows PowerShell: $env:PYTHONPATH="src"
python -m fedact.experiment --data data --profile quick      # short check
python -m fedact.experiment --data data --profile standard   # full experiment
```

If a run is interrupted, start it again with the same settings. Finished runs are reused.

## Front end

```bash
streamlit run app/streamlit_app.py
```

Upload a photo to see the predicted activity and the image regions the model used, or browse the results. It needs the trained models in `outputs/checkpoints/`.

## Tests

```bash
python -m pytest
```

The tests use small generated images, so they need neither the dataset nor internet access.

## Folders

```
app/          Streamlit front end
data/         Dataset instructions (images are not included)
notebooks/    Kaggle and Colab notebooks, built from src/ by scripts/build_notebook.py
outputs/      Figures, result tables, run logs and trained models
scripts/      Notebook builder and test data generator
src/fedact/   Data, models, federated training, evaluation, figures
tests/        Automated tests
```

## How the evaluation avoids misleading results

- Whole drivers are assigned to training, validation or test. Photos of one driver are video frames that look almost the same, so a random split would leak near-copies into the test set.
- The best round is chosen on validation drivers. Test drivers are only used at the end.
- There is no horizontal flip, because it would swap left-hand and right-hand activities.
- Accuracy for each training driver uses images kept out of training. These frames still resemble that driver's training frames, so use these numbers to compare drivers and methods, not as accuracy on new people.
- Unequal amounts are created by sampling, so that the total stays the same as in the equal case.

## Licence and citation

The code is under the [MIT licence](LICENSE). The dataset has its own rules on Kaggle. To cite this project, use [CITATION.cff](CITATION.cff) or the DOI [10.5281/zenodo.25541067](https://doi.org/10.5281/zenodo.25541067).
