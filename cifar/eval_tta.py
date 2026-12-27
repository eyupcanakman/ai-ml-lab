"""Sweep test-time augmentation on a SAVED checkpoint. No training, seconds not minutes.

TTA costs eval time only, so the number of views is the one knob in this project that can
be tuned after the fact. On CIFAR-10 it saturates by 6 views and the champion stops at 4.
On CIFAR-100 it was still climbing at 4 (+0.0136 from 0->2, then +0.0090 more from 2->4),
which is what this script exists to chase without paying 12 minutes per answer.

Defaults match cifar100_best.pt (the 125-epoch mixup 0.2 run, 0.7421 at 4 views).

    python eval_tta.py
    python eval_tta.py --model-file cifar100_best.pt --scales 28
    python eval_tta.py --model-file /tmp/c101_0.pt --dataset cifar10 --extra-test cifar10.1
"""
import argparse

import torch

from train_resnet import (TTA_VIEWS, ResNet, accuracy, load_cifar100, load_extra_test,
                          load_split)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-file", default="cifar100_best.pt")
    ap.add_argument("--dataset", default="cifar100", choices=["cifar10", "cifar100"])
    ap.add_argument("--device", default="mps")
    # architecture: must match whatever produced the checkpoint, or load_state_dict fails
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--blocks", default="1,2,2")
    ap.add_argument("--kernel", default="3,3,3/5")
    ap.add_argument("--stage-mult", default="1,2,4")
    ap.add_argument("--scales", default="",
                    help="comma list of extra resize-to-NxN view sets, e.g. '28' or '28,24'. "
                         "Global average pooling accepts any grid and this net trained at "
                         "8/16/20/24/28/32, so a rescaled view is a genuinely different "
                         "opinion rather than a nudged copy")
    ap.add_argument("--extra-test", default="",
                    help="also score a held-out set, e.g. cifar10.1 (cifar10 only)")
    args = ap.parse_args()

    device = torch.device(args.device)
    if args.dataset == "cifar100":
        n_classes, (X, y) = 100, load_cifar100("test")
    else:
        n_classes, (X, y) = 10, load_split("test", 1000)

    bl = [int(v) for v in args.blocks.split(",")]
    model = ResNet(bl[0] if len(bl) == 1 else bl, args.width, 0.0, 1, 0, "dense", "123",
                   "off", 0, 1, args.kernel, args.stage_mult, n_classes).to(device)
    model.load_state_dict(torch.load(args.model_file, map_location=device))
    model.eval()

    extra = [int(v) for v in args.scales.split(",") if v.strip()]
    sets = [("", (0,))] + [(f" @32+{s}", (0, s)) for s in extra]
    if len(extra) > 1:
        sets.append((" @32+" + "+".join(str(s) for s in extra), (0, *extra)))
    plans = [(f"{v} views", v) for v in range(1, len(TTA_VIEWS) + 1)]

    def sweep(Xe, ye, tag):
        print(f"\n{tag}  ({len(ye)} images, {args.model_file})")
        base = None
        for lab, sc in sets:
            for name, v in plans:
                a = accuracy(model, Xe, ye, device, views=v, scales=sc)
                if base is None:
                    base = a
                    print(f"  {name + lab:24s} {a:.4f}")
                else:
                    print(f"  {name + lab:24s} {a:.4f}  ({a - base:+.4f})")

    sweep(X, y, f"{args.dataset} test")
    for spec in [s.strip() for s in args.extra_test.split(",") if s.strip()]:
        Xe, ye = load_extra_test(spec)
        if int(ye.max()) >= n_classes:
            print(f"\nskipping {spec}: label spaces do not match")
            continue
        sweep(Xe, ye, f"held-out {spec}")

    print("\nViews are TTA_VIEWS[:n]: 1 = plain, 2 adds the flip, then shifted pairs.")
    print("Odd counts include a view without its flip partner, so expect a sawtooth --")
    print("only the even counts are balanced and worth adopting.")


if __name__ == "__main__":
    main()
