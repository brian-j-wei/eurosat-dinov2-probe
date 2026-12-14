"""==== baseline evaluation ====
Small CNN from scratch. Flip/rot90 aug, AdamW. 5-fold CV over lr; epochs from mean CV curve."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from common import SEED, Timer, cv, load_arrays, load_splits, runs, save_run

LRS = [3e-4, 1e-3, 3e-3]
MAX_EPOCHS = {"20": 300, "100": 100, "all": 30}
BATCH = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2))


class SmallCNN(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def augment(x):
    n = x.shape[0]
    x = torch.where((torch.rand(n, device=x.device) < 0.5)[:, None, None, None], x.flip(3), x)
    x = torch.where((torch.rand(n, device=x.device) < 0.5)[:, None, None, None], x.flip(2), x)
    k = torch.randint(0, 4, (n,), device=x.device)
    out = x.clone()
    for r in (1, 2, 3):
        if (m := k == r).any():
            out[m] = torch.rot90(x[m], r, dims=(2, 3))
    return out


class Data:
    """All tiles on GPU (uint8); per-batch normalization."""

    def __init__(self, images):
        self.x = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous().to(DEVICE)

    def stats(self, idx):
        x = self.x[torch.as_tensor(idx, device=DEVICE)].float() / 255
        return x.mean((0, 2, 3), keepdim=True), x.std((0, 2, 3), keepdim=True)

    def batch(self, idx, mean, std):
        return (self.x[torch.as_tensor(idx, device=DEVICE)].float() / 255 - mean) / std


@torch.inference_mode()
def predict(model, data, idx, mean, std):
    model.eval()
    out = [model(data.batch(idx[i:i + 512], mean, std)).argmax(1) for i in range(0, len(idx), 512)]
    return torch.cat(out).cpu().numpy()


def train(data, labels, idx, lr, epochs, seed, mean, std, val_idx=None):
    """Returns model + per-epoch val macro-F1 (if val_idx)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SmallCNN().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    y_all = torch.as_tensor(labels, device=DEVICE)
    curve = []
    for _ in range(epochs):
        model.train()
        order = rng.permutation(idx)
        for i in range(0, len(order), BATCH):
            b = order[i:i + BATCH]
            loss = F.cross_entropy(model(augment(data.batch(b, mean, std))),
                                   y_all[torch.as_tensor(b, device=DEVICE)])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if val_idx is not None:
            curve.append(f1_score(labels[val_idx], predict(model, data, val_idx, mean, std),
                                  average="macro"))
    return model, curve


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def main():
    images, labels, _ = load_arrays()
    splits = load_splits()
    test = np.asarray(splits["test"])
    data = Data(images)
    torch.backends.cudnn.benchmark = True

    for budget, seed, idx in runs(splits):
        run_seed = SEED + seed
        folds = [(idx[a], idx[b]) for a, b in cv().split(idx, labels[idx])]
        best = (-1, None, None)  # (cv f1, lr, epochs)
        with Timer() as t_tune:
            for lr in LRS:
                curves = []
                for tr, va in folds:
                    mean, std = data.stats(tr)
                    curves.append(train(data, labels, tr, lr, MAX_EPOCHS[budget], run_seed,
                                        mean, std, va)[1])
                mean_curve = np.mean(curves, axis=0)
                ep = int(np.argmax(mean_curve))
                if mean_curve[ep] > best[0]:
                    best = (float(mean_curve[ep]), lr, ep + 1)
            sync()

        cv_f1, lr, epochs = best
        mean, std = data.stats(idx)
        with Timer() as t_fit:
            model, _ = train(data, labels, idx, lr, epochs, run_seed, mean, std)
            sync()
        predict(model, data, test, mean, std)  # warm-up, untimed
        sync()
        with Timer() as t_inf:
            pred = predict(model, data, test, mean, std)
            sync()

        save_run("small_cnn", budget, seed, len(idx), labels[test], pred,
                 {"tune_s": t_tune.seconds, "fit_s": t_fit.seconds, "infer_s": t_inf.seconds},
                 {"lr": lr, "epochs": epochs, "cv_macro_f1": round(cv_f1, 4)})


if __name__ == "__main__":
    main()
