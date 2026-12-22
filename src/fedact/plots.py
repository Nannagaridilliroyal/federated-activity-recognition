"""All figures. Colours are colour-blind safe and fixed per method."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import auc, confusion_matrix, roc_curve

from .config import CLASS_NAMES, NUM_CLASSES

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE = "#257de0", "#f47230"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titlelocation": "left",
    "axes.axisbelow": True, "grid.color": GRID, "legend.frameon": False,
})


def _save(fig, folder, name):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png")
    plt.close(fig)


def class_distribution(df, folder):
    counts = df["label"].value_counts().reindex(range(NUM_CLASSES), fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bars = ax.barh(CLASS_NAMES, counts, color=BLUE, height=0.65)
    ax.bar_label(bars, padding=3, color=MUTED, fontsize=9)
    ax.invert_yaxis()
    ax.set(title="Images per class", xlabel="Images")
    _save(fig, folder, "class_distribution")


def driver_distribution(df, folder):
    counts = df["driver"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.bar(counts.index, counts, color=BLUE, width=0.7)
    ax.grid(axis="y")
    ax.tick_params(axis="x", rotation=90)
    ax.set(title="Images per driver in the original dataset", ylabel="Images")
    _save(fig, folder, "driver_distribution")


def client_sizes(sizes, folder):
    order = sorted(sizes["unequal"], key=sizes["unequal"].get)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, name in zip(axes, ["equal", "unequal"]):
        ax.bar(order, [sizes[name][d] for d in order], color=BLUE, width=0.7)
        ax.grid(axis="y")
        ax.tick_params(axis="x", rotation=90)
        ax.set_title(f"{name.capitalize()} contribution")
    axes[0].set_ylabel("Training images")
    _save(fig, folder, "client_sizes")


def curves(history, title, folder, name):
    rounds = [h["round"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, key, label in zip(axes, ["loss", "acc"], ["Loss", "Accuracy"]):
        ax.plot(rounds, [h[f"train_{key}"] for h in history], color=BLUE, lw=2, label="Training")
        ax.plot(rounds, [h[f"val_{key}"] for h in history], color=ORANGE, lw=2,
                label="Validation (unseen drivers)")
        ax.grid(axis="y")
        ax.set(title=label, xlabel="Round")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[1].set_ylim(0, 1)
    axes[0].legend()
    fig.suptitle(title, x=0.07, ha="left")
    fig.tight_layout()
    _save(fig, folder, name)


def confusion(y, pred, title, folder, name):
    cm = confusion_matrix(y, pred, labels=range(NUM_CLASSES))
    share = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if cm[i, j]:
                ax.text(j, i, f"{share[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if share[i, j] > 0.45 else INK)
    ax.set_xticks(range(NUM_CLASSES), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(NUM_CLASSES), CLASS_NAMES)
    ax.set(title=title, xlabel="Predicted", ylabel="True")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Share of the true class")
    _save(fig, folder, name)


def roc(y, probs, title, folder, name):
    """One small panel per class, because ten overlapping lines cannot be told apart."""
    fig, axes = plt.subplots(2, 5, figsize=(11, 4.8), sharex=True, sharey=True)
    for c, ax in enumerate(axes.flat):
        ax.plot([0, 1], [0, 1], color="#c2c2c2", lw=1)
        ax.set_title(CLASS_NAMES[c], fontsize=9)
        truth = y == c
        if truth.any() and not truth.all():
            fpr, tpr, _ = roc_curve(truth, probs[:, c])
            ax.plot(fpr, tpr, color=BLUE, lw=2)
            ax.text(0.95, 0.08, f"AUC {auc(fpr, tpr):.3f}", ha="right", fontsize=9)
    fig.supxlabel("False positive rate", color=MUTED, fontsize=10)
    fig.supylabel("True positive rate", color=MUTED, fontsize=10)
    fig.suptitle(title, x=0.07, ha="left")
    fig.tight_layout(rect=(0.02, 0, 1, 1))
    _save(fig, folder, name)


def method_comparison(summary, folder):
    """Dot plot of unseen-driver accuracy with one standard deviation over seeds."""
    models = list(summary["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 3.6), sharex=True, squeeze=False)
    for ax, model in zip(axes[0], models):
        s = summary[summary["model"] == model]
        pos = np.arange(len(s))
        ax.errorbar(s["test_acc_mean"], pos, xerr=s["test_acc_std"].fillna(0), fmt="o",
                    color=BLUE, ms=8, lw=2)
        for p, v in zip(pos, s["test_acc_mean"]):
            ax.annotate(f"{v:.3f}", (v, p), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=9, color=INK)
        ax.set_yticks(pos, s["method"])
        ax.set_ylim(len(s) - 0.5, -0.7)
        ax.grid(axis="x")
        ax.set(title=model, xlabel="Accuracy on unseen drivers")
    fig.tight_layout()
    _save(fig, folder, "method_comparison")


def low_high_gap(summary, folder):
    """Accuracy of the clients with the least and the most data, for each method."""
    models = list(summary["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 3.8), sharex=True, squeeze=False)
    for ax, model in zip(axes[0], models):
        s = summary[summary["model"] == model]
        pos = np.arange(len(s))
        ax.hlines(pos, s["low_acc_mean"], s["high_acc_mean"], color="#c2c2c2", lw=2, zorder=1)
        ax.scatter(s["low_acc_mean"], pos, color=ORANGE, s=70, label="Third with least data", zorder=2)
        ax.scatter(s["high_acc_mean"], pos, color=BLUE, s=70, label="Third with most data", zorder=2)
        ax.set_yticks(pos, s["method"])
        ax.invert_yaxis()
        ax.grid(axis="x")
        ax.set(title=model, xlabel="Accuracy on the clients' own held-out images")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2)
    fig.tight_layout()
    _save(fig, folder, "low_vs_high_contributors")


def example_grid(images, titles, folder, name, cols=5):
    rows = int(np.ceil(len(images) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.3 * cols, 2.6 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, im, t in zip(axes.flat, images, titles):
        ax.imshow(im)
        ax.set_title(t, fontsize=8, loc="center")
    fig.tight_layout()
    _save(fig, folder, name)
