"""Build the Kaggle and Colab notebooks from the source files, so they never differ."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
MODULES = [
    ("config.py", "Settings", "Every number that affects a result is here. The `standard` profile gives the reported results and `quick` is a short check."),
    ("data.py", "Loading, preprocessing, splits and augmentation", "Images are resized to 128 x 128 and normalised with the ImageNet mean and standard deviation. Whole **drivers** go to train, validation or test, because frames of one driver look almost the same. There is no horizontal flip, because it would swap left-hand and right-hand activities."),
    ("models.py", "The custom CNN and the transfer learning model", "The CNN has four convolution blocks and is trained from scratch. ResNet18 starts from ImageNet weights and is fine-tuned."),
    ("federated.py", "Training", "In each round every driver trains a copy of the global model on their own images, and the server averages the copies with weights proportional to `n_k ** alpha`. FedProx adds a penalty for moving far from the global model."),
    ("gradcam.py", "Grad-CAM", "Shows which image regions the model used."),
    ("plots.py", "Figures", "Each function saves one figure."),
    ("experiment.py", "Experiment runner", "Trains each model with each method and seed, then writes tables and figures. Finished runs are saved, so an interrupted run continues where it stopped."),
]
INTRO = """# Federated activity recognition when users contribute unequal data

Each driver in the State Farm Distracted Driver dataset is treated as one user of a federated learning system. The notebook compares a CNN trained from scratch with a pretrained ResNet18, and tests what happens when some drivers contribute far fewer images than others.

**Before you run it**

1. Accept the rules on the [competition page](https://www.kaggle.com/c/state-farm-distracted-driver-detection), then use *Add Input* to add the competition data.
2. In the notebook settings, choose a GPU accelerator and turn Internet on. Internet is needed for the ImageNet weights.
3. Choose *Save Version*, then *Save & Run All*."""
INTRO_COLAB = INTRO.split("**Before you run it**")[0] + """**Before you run it**

1. Accept the rules on the [competition page](https://www.kaggle.com/c/state-farm-distracted-driver-detection).
2. Choose *Runtime > Change runtime type* and pick a T4 GPU.
3. Choose *Runtime > Run all*. When the login box appears, enter your Kaggle API token from *Kaggle > Settings > API*.
4. Keep this tab open until `fedact_outputs.zip` downloads."""
LOGIN = """import kagglehub

kagglehub.login()"""
DOWNLOAD = """# About 4 GB. This fails if the login above is not finished or the rules are not accepted.
DATA_PATH = kagglehub.competition_download("state-farm-distracted-driver-detection")
print(DATA_PATH)"""
RUN = """import sys
from pathlib import Path

sys.path.insert(0, ".")
import torch
from fedact.data import find_data_root, load_metadata
from fedact.models import build_model

# Fail now, not after an hour, if a notebook setting is missing.
if not torch.cuda.is_available():
    print("WARNING: no GPU found. The standard profile would be very slow.")
build_model("resnet18", pretrained=True)  # downloads the ImageNet weights, needs Internet on

PROFILE = "standard"  # use "quick" for a short check of the whole pipeline
OUT = Path("outputs")
DATA_ROOT = find_data_root("/kaggle/input" if Path("/kaggle/input").exists() else "data")
meta = load_metadata(DATA_ROOT)
print(DATA_ROOT, meta.shape)
meta.groupby("driver").size().describe()"""
SHOW = """import pandas as pd
from IPython.display import Image, Markdown, display

for name in ["class_distribution", "driver_distribution", "client_sizes", "method_comparison",
             "low_vs_high_contributors", "curves_cnn", "curves_resnet18", "confusion_matrix_cnn",
             "confusion_matrix_resnet18", "roc_cnn", "roc_resnet18"]:
    display(Image(str(OUT / "figures" / f"{name}.png"), width=850))"""
REPORT = """for m in ["cnn", "resnet18"]:
    display(Markdown(f"**Classification report: {m}**"))
    display(pd.read_csv(OUT / "results" / f"classification_report_{m}.csv", index_col=0).round(3))
    display(Markdown("Most frequent confusions"))
    errors = OUT / "results" / f"top_errors_{m}.csv"
    display(pd.read_csv(errors).head(8))"""
PHOTOS = """for path in sorted((OUT / "figures_with_photos").glob("*.png")):
    print(path.stem)
    display(Image(str(path), width=900))"""
PACK = """print("Download fedact_outputs.zip from the Output tab.")"""


def build(target="kaggle"):
    colab = target == "colab"
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    cells = [md(INTRO_COLAB if colab else INTRO)]
    if colab:
        cells += [md("## 0. Sign in to Kaggle and download the dataset"), code(LOGIN), code(DOWNLOAD)]
    cells.append(code("!mkdir -p fedact && touch fedact/__init__.py"))
    for i, (name, title, text) in enumerate(MODULES, 1):
        source = (ROOT / "src" / "fedact" / name).read_text().rstrip()
        cells += [md(f"## {i}. {title}\n\n{text}"), code(f"%%writefile fedact/{name}\n{source}")]
    run = RUN
    pack = PACK
    if colab:
        run = RUN.replace('"/kaggle/input" if Path("/kaggle/input").exists() else "data"', "DATA_PATH")
        pack = PACK.replace('print("Download fedact_outputs.zip from the Output tab.")',
                            'from google.colab import files\n\nfiles.download("fedact_outputs.zip")')
        assert run != RUN and pack != PACK
    cells += [
        md("## 8. Find the dataset"), code(run),
        md("## 9. Run all experiments"),
        code("from fedact.experiment import run_all\n\n# Outputs are refreshed after every seed. Add max_hours=... to limit the total time.\nsummary = run_all(DATA_ROOT, OUT, PROFILE)\nsummary.round(3)"),
        md("## 10. Figures\n\nThe confusion matrices and ROC curves use drivers that no model saw during training."), code(SHOW),
        md("## 11. Classification reports and error analysis"), code(REPORT),
        md("## 12. Grad-CAM\n\nBright regions had the most influence. `errors` shows the most confident mistakes. These figures contain driver photos, so check the competition rules before you publish them."), code(PHOTOS),
        md("## 13. Download the outputs\n\n`run_all` has packed the figures, tables, run logs and the two trained models into one zip file."), code(pack),
    ]
    nb = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
        **({"accelerator": "GPU", "colab": {"gpuType": "T4"}} if colab else {})})
    for i, c in enumerate(nb.cells):
        c["id"] = f"cell-{i}"
    path = ROOT / "notebooks" / f"fedact_{target}.ipynb"
    path.parent.mkdir(exist_ok=True)
    nbf.write(nb, path)
    return path


if __name__ == "__main__":
    print(build("kaggle"), build("colab"))
