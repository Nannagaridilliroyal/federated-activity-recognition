# Federated activity recognition when users contribute unequal data

**Authors:** Nannagari Dilli and Sairohith Padamatinti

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

Every method uses the same total number of training images. Each one is run with a **custom CNN** trained from scratch and with a **ResNet18** pretrained on ImageNet, over three random seeds.

## Results

These are preliminary results from one random seed (seed 0), so small differences may be chance. "Unseen" is accuracy on the five test drivers. "Low" and "High" are accuracy on held-out photos of the training drivers with the least and the most data (a third each, always grouped by the unequal setting).

| Method | CNN unseen | CNN low | CNN high | ResNet18 unseen | ResNet18 low | ResNet18 high |
|---|---|---|---|---|---|---|
| Centralised (reference) | 69.1% | 76.6% | 95.4% | 87.1% | 97.2% | 98.8% |
| FedAvg, equal data | 30.3% | 23.8% | 31.2% | 89.1% | 97.5% | 95.8% |
| FedAvg, unequal data | 34.7% | 26.2% | 41.9% | 84.7% | 77.9% | 97.7% |
| Tempered weights, unequal data | 33.5% | 28.4% | 38.8% | 83.5% | 87.6% | 97.9% |
| Uniform weights, unequal data | 35.4% | 27.0% | 31.0% | 84.0% | 91.2% | 95.4% |
| FedProx, unequal data | 34.4% | 26.9% | 40.4% | 84.8% | 77.2% | 97.5% |

Running the experiment writes the tables to `outputs/results/` and the figures to `outputs/figures/`.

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

The code is under the [MIT licence](LICENSE). The dataset has its own rules on Kaggle. To cite this project, use [CITATION.cff](CITATION.cff).
