"""Local training, FedAvg / tempered / uniform averaging, FedProx and centralised training."""
from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from .config import Config
from .data import augment, normalise


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, images, idx, device, batch_size: int = 256) -> np.ndarray:
    """Class probabilities for the images at `idx`."""
    model.eval()
    out = []
    for part in np.array_split(idx, max(1, int(np.ceil(len(idx) / batch_size)))):
        logits = model(normalise(images[torch.as_tensor(part)].to(device)))
        out.append(logits.softmax(1).cpu().numpy())
    return np.concatenate(out)


def score(probs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Accuracy, macro-F1 and cross-entropy."""
    pred = probs.argmax(1)
    return {
        "acc": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "loss": float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-7, 1)).mean()),
    }


def train_local(model, images, labels, idx, epochs, lr, cfg: Config, device, rng, mu: float = 0.0):
    """Train `model` in place on one client's images. `mu` > 0 adds the FedProx term.

    Training uses full precision. Mixed precision may skip the first steps while
    it finds a loss scale, and a client with 20 images only has one step per epoch.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    anchor = [p.detach().clone() for p in params] if mu > 0 else None
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    loss_sum = correct = seen = 0
    model.train()
    for _ in range(epochs):
        order = rng.permutation(idx)
        for start in range(0, len(order), cfg.batch_size):
            part = torch.as_tensor(order[start:start + cfg.batch_size])
            x = normalise(augment(images[part].to(device)))
            y = labels[part].to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            total = loss
            if mu > 0:  # keep the client close to the global model
                total = loss + mu / 2 * sum(((p - a) ** 2).sum() for p, a in zip(params, anchor))
            total.backward()
            opt.step()
            loss_sum += loss.item() * len(part)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(part)
    return loss_sum / seen, correct / seen


def client_weights(sizes, alpha: float) -> np.ndarray:
    """Averaging weights proportional to n_k ** alpha.

    alpha = 1 is FedAvg, alpha = 0 gives every client the same say, and
    alpha = 0.5 sits between the two.
    """
    w = np.asarray(sizes, dtype=float) ** alpha
    return w / w.sum()


def average_states(states: list[dict], weights) -> dict:
    """Weighted average of model parameters."""
    out = {}
    for key, ref in states[0].items():
        if ref.is_floating_point():
            out[key] = sum(s[key] * float(w) for s, w in zip(states, weights))
        else:
            out[key] = ref.clone()
    return out


def _track_best(best, model, metrics, step):
    """Keep the weights with the highest validation macro-F1. Test data is never used here."""
    if best is None or metrics["macro_f1"] > best["macro_f1"]:
        return {"macro_f1": metrics["macro_f1"], "round": step,
                "state": copy.deepcopy(model.state_dict())}
    return best


def train_federated(model, images, labels, clients: dict, val_idx, cfg: Config, lr, device,
                    seed: int, alpha: float = 1.0, mu: float = 0.0):
    """Run `cfg.rounds` rounds. All clients take part in every round."""
    rng = np.random.default_rng(seed)
    y = labels.numpy()
    names = sorted(clients)
    sizes = np.array([len(clients[c]) for c in names])
    weights = client_weights(sizes, alpha)
    worker = copy.deepcopy(model)
    history, best = [], None
    for rnd in range(1, cfg.rounds + 1):
        start_state = copy.deepcopy(model.state_dict())
        states, losses, accs = [], [], []
        for c in names:
            worker.load_state_dict(start_state)
            loss, acc = train_local(worker, images, labels, clients[c], cfg.local_epochs, lr,
                                    cfg, device, rng, mu)
            states.append(copy.deepcopy(worker.state_dict()))
            losses.append(loss)
            accs.append(acc)
        model.load_state_dict(average_states(states, weights))
        val = score(predict(model, images, val_idx, device), y[val_idx])
        share = sizes / sizes.sum()
        history.append({"round": rnd, "train_loss": float(share @ losses),
                        "train_acc": float(share @ accs), "val_loss": val["loss"],
                        "val_acc": val["acc"], "val_macro_f1": val["macro_f1"]})
        best = _track_best(best, model, val, rnd)
    model.load_state_dict(best["state"])
    return model, history, best["round"]


def train_centralised(model, images, labels, clients: dict, val_idx, cfg: Config, lr, device, seed):
    """Upper reference: the same images pooled on one machine, same number of epochs."""
    rng = np.random.default_rng(seed)
    y = labels.numpy()
    idx = np.concatenate([clients[c] for c in sorted(clients)])
    history, best = [], None
    for rnd in range(1, cfg.rounds + 1):
        loss, acc = train_local(model, images, labels, idx, cfg.local_epochs, lr, cfg, device, rng)
        val = score(predict(model, images, val_idx, device), y[val_idx])
        history.append({"round": rnd, "train_loss": loss, "train_acc": acc, "val_loss": val["loss"],
                        "val_acc": val["acc"], "val_macro_f1": val["macro_f1"]})
        best = _track_best(best, model, val, rnd)
    model.load_state_dict(best["state"])
    return model, history, best["round"]
