"""Runs every experiment and writes all tables, figures and checkpoints."""
from __future__ import annotations

import argparse
import json
import platform
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, roc_auc_score

from . import plots
from .config import CLASS_NAMES, NUM_CLASSES, Config, get_config
from .data import (assign_sizes, find_data_root, load_images, load_metadata, make_clients,
                   split_client_holdout, split_drivers)
from .federated import predict, score, seed_everything, train_centralised, train_federated
from .gradcam import grad_cam, overlay
from .models import MODEL_NAMES, build_model

# name -> (label, scenario, settings). `None` settings means centralised training.
METHODS = {
    "centralised": ("Centralised (reference)", "unequal", None),
    "equal_fedavg": ("Equal data, FedAvg", "equal", {"alpha": 1.0}),
    "unequal_fedavg": ("Unequal data, FedAvg", "unequal", {"alpha": 1.0}),
    "unequal_tempered": ("Unequal, tempered weights", "unequal", {"alpha": 0.5}),
    "unequal_uniform": ("Unequal, uniform weights", "unequal", {"alpha": 0.0}),
    "unequal_fedprox": ("Unequal, FedProx", "unequal", {"alpha": 1.0, "prox": True}),
}


def group_metrics(client_acc: dict[str, float], sizes: dict[str, int]) -> dict[str, float]:
    """Compare the third of clients with the least data against the third with the most.

    The groups always come from the unequal scenario, so the same drivers are
    compared when the data is equal and when it is not.
    """
    order = sorted(sizes, key=sizes.get)
    k = max(1, len(order) // 3)
    low = float(np.mean([client_acc[d] for d in order[:k]]))
    high = float(np.mean([client_acc[d] for d in order[-k:]]))
    return {"low_acc": low, "high_acc": high, "gap": high - low,
            "worst_client_acc": min(client_acc.values()),
            "client_acc_std": float(np.std(list(client_acc.values())))}


def run_one(model_name, method, seed, data, cfg: Config, device, out: Path) -> dict:
    """Train and evaluate one combination, or reuse its saved result."""
    tag = f"{model_name}__{method}__seed{seed}"
    result_file = out / "runs" / f"{tag}.json"
    if result_file.exists():
        saved = json.loads(result_file.read_text())
        # The list of seeds does not affect a single run, so it may differ.
        current = json.loads(json.dumps(cfg.to_dict()))
        if {**saved["config"], "seeds": None} == {**current, "seeds": None}:
            print(f"[skip] {tag}", flush=True)
            return saved
    images, labels, y = data["images"], data["labels"], data["labels"].numpy()
    label, scenario, settings = METHODS[method]
    sizes = assign_sizes(data["pools"], cfg, seed)
    clients = make_clients(data["df"], data["pools"], sizes[scenario], seed)
    seed_everything(seed)
    model = build_model(model_name, cfg.pretrained, seed).to(device)
    lr = cfg.lr_cnn if model_name == "cnn" else cfg.lr_transfer
    start = time.time()
    if settings is None:
        model, history, best = train_centralised(
            model, images, labels, clients, data["val_idx"], cfg, lr, device, seed)
    else:
        mu = cfg.prox_mu if settings.get("prox") else 0.0
        model, history, best = train_federated(
            model, images, labels, clients, data["val_idx"], cfg, lr, device, seed,
            alpha=settings["alpha"], mu=mu)
    probs = predict(model, images, data["test_idx"], device)
    y_test = y[data["test_idx"]]
    test = score(probs, y_test)
    client_acc = {d: score(predict(model, images, h, device), y[h])["acc"]
                  for d, h in data["holdouts"].items()}
    result = {
        "model": model_name, "method": method, "label": label, "seed": seed, "best_round": best,
        "seconds": round(time.time() - start, 1), "test": test, "client_acc": client_acc,
        "client_sizes": sizes[scenario], "groups": group_metrics(client_acc, sizes["unequal"]),
        "history": history, "config": cfg.to_dict(),
    }
    (out / "runs").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "runs" / f"{tag}.npz", probs=probs.astype(np.float32), y=y_test)
    if seed == cfg.seeds[0]:
        (out / "checkpoints").mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out / "checkpoints" / f"{model_name}__{method}.pt")
    result_file.write_text(json.dumps(result, indent=1))
    print(f"[done] {tag}: unseen-driver accuracy {test['acc']:.3f}, "
          f"low/high contributors {result['groups']['low_acc']:.3f}/"
          f"{result['groups']['high_acc']:.3f}, {result['seconds']:.0f}s", flush=True)
    return result


def prepare(data_root, cfg: Config) -> dict:
    """Load the images and build the driver-level splits."""
    df = load_metadata(find_data_root(data_root))
    print(f"{len(df)} images, {df['driver'].nunique()} drivers. Loading...", flush=True)
    images = load_images(df["path"].tolist(), cfg.image_size, cfg.num_workers)
    split = split_drivers(df, cfg)
    pools, holdouts = split_client_holdout(df, split["train"], cfg)
    return {
        "df": df, "images": images, "labels": torch.tensor(df["label"].tolist()),
        "split": split, "pools": pools, "holdouts": holdouts,
        "val_idx": df.index[df["driver"].isin(split["val"])].to_numpy(copy=True),
        "test_idx": df.index[df["driver"].isin(split["test"])].to_numpy(copy=True),
    }


def write_tables(results: list[dict], folder: Path) -> pd.DataFrame:
    """Per-seed results, the summary over seeds, and per-client accuracy."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = [{"model": MODEL_NAMES[r["model"]], "method": r["label"], "seed": r["seed"],
             "test_acc": r["test"]["acc"], "test_macro_f1": r["test"]["macro_f1"], **r["groups"],
             "best_round": r["best_round"], "seconds": r["seconds"]} for r in results]
    runs = pd.DataFrame(rows)
    runs.to_csv(folder / "all_runs.csv", index=False)
    metrics = ["test_acc", "test_macro_f1", "low_acc", "high_acc", "gap", "worst_client_acc"]
    summary = runs.groupby(["model", "method"], sort=False)[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(folder / "summary.csv", index=False)
    pd.DataFrame([
        {"model": MODEL_NAMES[r["model"]], "method": r["label"], "seed": r["seed"], "driver": d,
         "train_images": r["client_sizes"][d], "holdout_acc": a}
        for r in results for d, a in r["client_acc"].items()
    ]).to_csv(folder / "per_client.csv", index=False)
    pd.DataFrame([
        {"model": MODEL_NAMES[r["model"]], "method": r["label"], "seed": r["seed"], **h}
        for r in results for h in r["history"]
    ]).to_csv(folder / "history.csv", index=False)
    return summary


def detailed_report(result: dict, data: dict, cfg: Config, device, out: Path) -> None:
    """Curves, confusion matrix, ROC, classification report, errors and Grad-CAM for one run."""
    name, title = result["model"], f"{MODEL_NAMES[result['model']]}, {result['label']}"
    tag = f"{name}__{result['method']}__seed{result['seed']}"
    saved = np.load(out / "runs" / f"{tag}.npz")
    probs, y = saved["probs"], saved["y"]
    pred = probs.argmax(1)
    figs, res, private = out / "figures", out / "results", out / "figures_with_photos"
    plots.curves(result["history"], title, figs, f"curves_{name}")
    plots.confusion(y, pred, f"{title}: unseen drivers", figs, f"confusion_matrix_{name}")
    plots.roc(y, probs, f"{title}: ROC on unseen drivers", figs, f"roc_{name}")
    report = classification_report(y, pred, labels=range(NUM_CLASSES), target_names=CLASS_NAMES,
                                   output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(res / f"classification_report_{name}.csv")
    present = np.unique(y)
    if len(present) == NUM_CLASSES:
        auc = roc_auc_score(y, probs, multi_class="ovr", average="macro")
        (res / f"auc_{name}.json").write_text(json.dumps({"macro_auc": float(auc)}))
    # Error analysis: the class pairs that are confused most often
    wrong = pred != y
    pairs = pd.DataFrame({"true": [CLASS_NAMES[i] for i in y[wrong]],
                          "predicted": [CLASS_NAMES[i] for i in pred[wrong]]})
    pairs.value_counts().rename("images").reset_index().to_csv(
        res / f"top_errors_{name}.csv", index=False)
    model = build_model(name, pretrained=False).to(device)
    model.load_state_dict(torch.load(out / "checkpoints" / f"{name}__{result['method']}.pt",
                                     map_location=device, weights_only=True))
    # Confident mistakes, then one correct example per class
    idx = data["test_idx"]
    worst = np.where(wrong)[0][np.argsort(-probs[wrong].max(1))][:10]
    right = [np.where(~wrong & (y == c))[0][:1] for c in range(NUM_CLASSES)]
    right = np.concatenate(right).astype(int)
    for picks, fname in [(worst, "errors"), (right, "gradcam_correct")]:
        if not len(picks):
            continue
        ims, titles = [], []
        for i in picks:
            image = data["images"][idx[i]]
            cam, _, _ = grad_cam(model, image, device, int(pred[i]))
            ims.append(overlay(image, cam))
            titles.append(f"true: {CLASS_NAMES[y[i]]}\npred: {CLASS_NAMES[pred[i]]}")
        plots.example_grid(ims, titles, private, f"{fname}_{name}")


def run_all(data_root, out="outputs", profile="standard", cfg: Config | None = None,
            models=("cnn", "resnet18"), methods=tuple(METHODS),
            max_hours: float | None = None) -> pd.DataFrame:
    """Finish one seed at a time and refresh all outputs after each.

    With `max_hours`, a new seed only starts if it should finish in time.
    """
    start = time.time()
    out = Path(out)
    cfg = cfg or get_config(profile)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    data = prepare(data_root, cfg)
    df = data["df"]
    figs = out / "figures"
    plots.class_distribution(df, figs)
    plots.driver_distribution(df, figs)
    plots.client_sizes(assign_sizes(data["pools"], cfg, cfg.seeds[0]), figs)
    results, last = [], 0.0
    for seed in cfg.seeds:
        begin = time.time()
        if results and max_hours and begin - start + last > max_hours * 3600:
            print(f"Time limit: stopped before seed {seed}", flush=True)
            break
        results += [run_one(m, k, seed, data, cfg, device, out) for m in models for k in methods]
        summary = write_outputs(results, data, cfg, device, out, profile)
        last = time.time() - begin
        print(f"All outputs updated after seed {seed}", flush=True)
    return summary


def write_outputs(results, data, cfg: Config, device, out: Path, profile: str) -> pd.DataFrame:
    """Tables, figures, run information and a zip file for the runs finished so far."""
    df, res, figs = data["df"], out / "results", out / "figures"
    summary = write_tables(results, res)
    plots.method_comparison(summary, figs)
    plots.low_high_gap(summary, figs)
    for main in results:
        if main["method"] == "unequal_fedavg" and main["seed"] == cfg.seeds[0]:
            detailed_report(main, data, cfg, device, out)
    (res / "run_info.json").write_text(json.dumps({
        "profile": profile, "config": cfg.to_dict(), "split": data["split"],
        "seeds_finished": sorted({r["seed"] for r in results}),
        "dataset": {"images": len(df), "drivers": int(df["driver"].nunique()),
                    "per_class": df["label"].value_counts().sort_index().tolist(),
                    "per_driver": df["driver"].value_counts().sort_index().to_dict()},
        "python": platform.python_version(), "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "train_seconds": round(sum(r["seconds"] for r in results), 1),
    }, indent=1))
    with zipfile.ZipFile(out.parent / "fedact_outputs.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for pattern in ["figures/*", "results/*", "runs/*.json", "checkpoints/*__unequal_fedavg.pt"]:
            for f in sorted(out.glob(pattern)):
                z.write(f, Path("outputs") / f.relative_to(out))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="folder with driver_imgs_list.csv")
    p.add_argument("--out", default="outputs")
    p.add_argument("--profile", default="standard", choices=["quick", "standard"])
    a = p.parse_args()
    print(run_all(a.data, a.out, a.profile).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
