"""
Speed benchmark for the trained detector.

    python benchmark.py
    python benchmark.py --image "C:\\path\\to\\photo.jpg"     # also times detection + alignment + network

Reports, on GPU (if available) and CPU:
  * model-only latency for ONE 224x224 image (median and 95th percentile, milliseconds, fp32)
  * model-only throughput for a batch of 64 (images/second, fp32)
  * with --image: the full per-image pipeline (face detection, alignment, network) in milliseconds
Parameters and GMACs are printed too. For stable numbers: plug the laptop in, use a high-performance power mode,
close other programs. The first run of anything is slow (warm-up), so the script discards warm-up iterations.
"""
import argparse
import statistics
import time

import torch

from model import build_model, count_gflops, count_params


def timeit(fn, n, sync):
    ts = []
    for _ in range(n):
        if sync:
            torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        if sync:
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    return statistics.median(ts), ts[int(0.95 * (len(ts) - 1))]


def load(ckpt, device):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    net = build_model(ck["model"], pretrained=False)
    net.load_state_dict(ck["state"])
    return net.to(device).eval(), ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/mobilenetv3_large_5attacks/best.pt")
    ap.add_argument("--image", default=None, help="optional photo for full-pipeline timing")
    ap.add_argument("--yunet", default="tools/face_detection_yunet_2023mar.onnx")
    ap.add_argument("--runs", type=int, default=100)
    args = ap.parse_args()

    cpu_net, ck = load(args.ckpt, "cpu")
    print(f"model {ck['model']}: {count_params(cpu_net):.2f}M params, ~{count_gflops(cpu_net):.2f} GMACs per 224x224 image")
    print(f"CPU threads used by torch: {torch.get_num_threads()}\n")

    devices = (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]
    for dev in devices:
        net, _ = load(args.ckpt, dev)
        sync = dev == "cuda"
        name = torch.cuda.get_device_name(0) if sync else "CPU"
        x1 = torch.randn(1, 3, 224, 224, device=dev)
        bs = 64 if sync else 16
        xb = torch.randn(bs, 3, 224, 224, device=dev)
        with torch.no_grad():
            for _ in range(20):                      # warm-up
                net(x1)
            med, p95 = timeit(lambda: net(x1), args.runs, sync)
            for _ in range(3):
                net(xb)
            bmed, _ = timeit(lambda: net(xb), 10, sync)
        print(f"[{name}] batch 1: median {med:.2f} ms, p95 {p95:.2f} ms | batch {bs}: {bs / (bmed / 1000):.0f} images/s")

    if args.image:
        from prepare_mad22 import YuNet, align, read_bgr
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        net, _ = load(args.ckpt, dev)
        detect = YuNet(args.yunet)
        bgr = read_bgr(args.image, 0)
        if bgr is None:
            raise SystemExit(f"could not read {args.image}")
        lm = detect(bgr)
        if lm is None:
            raise SystemExit("no face found in the image")
        from dataset import to_tensor

        def run_net():
            img = align(bgr, lm).crop((16, 0, 240, 224))
            with torch.no_grad():
                net(to_tensor(img).unsqueeze(0).to(dev))

        for _ in range(5):
            detect(bgr); run_net()
        sync = dev == "cuda"
        d_med, _ = timeit(lambda: detect(bgr), 30, False)
        a_med, _ = timeit(run_net, 30, sync)
        print(f"\nfull pipeline on {bgr.shape[1]}x{bgr.shape[0]} image ({dev}): "
              f"face detection {d_med:.1f} ms + align/crop/network {a_med:.1f} ms = {d_med + a_med:.1f} ms per image")


if __name__ == "__main__":
    main()