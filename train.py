"""
Train a lightweight morph attack detector on FFHQ-Morphs.

    python train.py                                  # default: mobilenetv3_large, pretrained, 15 epochs
    python train.py --model mobilenetv3_small --epochs 10
    python train.py --no-pretrained --name scratch   # from-scratch comparison

Outputs in runs/<name>/ :
    best.pt   best checkpoint by VALIDATION D-EER (also stores the val threshold for later test use)
    last.pt   latest checkpoint
    log.csv   one row per epoch
Holdout (fold 9) is evaluated once at the end with the validation threshold. MAD22 is NOT touched here.
"""
import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from dataset import get_loaders
from metrics import evaluate, fmt
from model import build_model, count_params


@torch.no_grad()
def predict(net, loader, device):
    net.eval()
    scores = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logit = net(x)
        scores.append(torch.sigmoid(logit.float()).cpu().numpy())
    return np.concatenate(scores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mobilenetv3_large")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=5, help="stop if val D-EER hasn't improved for N epochs")
    ap.add_argument("--manifests", default="data/manifests")
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = args.name or f"{args.model}{'_scratch' if args.no_pretrained else ''}"
    out = Path("runs") / name
    out.mkdir(parents=True, exist_ok=True)

    train_dl, val_dl, hold_dl = get_loaders(args.manifests, args.batch_size, args.workers)
    net = build_model(args.model, pretrained=not args.no_pretrained).to(device)
    net = net.to(memory_format=torch.channels_last)
    print(f"{name}: {count_params(net):.2f}M params on {device}")

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    lossf = nn.BCEWithLogitsLoss()

    log_path = out / "log.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_deer", "val_bpcer@apcer10", "val_thr", "secs"])

    best, bad = 1.0, 0
    for ep in range(1, args.epochs + 1):
        net.train()
        t0, tot, correct, n = time.time(), 0.0, 0, 0
        for x, y in train_dl:
            x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            y = y.float().to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logit = net(x)
            loss = lossf(logit.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(y); n += len(y)
            correct += ((logit.detach() > 0).float() == y).sum().item()

        scores = predict(net, val_dl, device)
        res = evaluate(scores, val_dl.dataset.labels, val_dl.dataset.attacks)
        secs = time.time() - t0
        print(f"[{ep:2d}/{args.epochs}] loss {tot/n:.4f} acc {correct/n:.3f} | VAL {fmt(res)} | {secs:.0f}s")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([ep, f"{tot/n:.4f}", f"{correct/n:.4f}", f"{res['deer']:.4f}",
                                    f"{res['bpcer@apcer10']:.4f}", f"{res['eer_thr']:.4f}", f"{secs:.0f}"])

        ckpt = {"model": args.model, "state": net.state_dict(), "epoch": ep,
                "val_deer": res["deer"], "val_thr": res["eer_thr"], "args": vars(args)}
        torch.save(ckpt, out / "last.pt")
        if res["deer"] < best:
            best, bad = res["deer"], 0
            torch.save(ckpt, out / "best.pt")
            print("      ^ new best")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop: no val D-EER improvement for {args.patience} epochs")
                break

    # final: reload best, evaluate holdout ONCE with the validation threshold
    ck = torch.load(out / "best.pt", map_location=device)
    net.load_state_dict(ck["state"])
    scores = predict(net, hold_dl, device)
    res = evaluate(scores, hold_dl.dataset.labels, hold_dl.dataset.attacks, thr=ck["val_thr"])
    print(f"\nBEST epoch {ck['epoch']} (val D-EER {ck['val_deer']*100:.2f}%)")
    print(f"HOLDOUT (val threshold {ck['val_thr']:.3f}): {fmt(res)}")


if __name__ == "__main__":
    main()
