"""Command line interface: predict, train, evaluate, cluster."""

import argparse
import sys
from pathlib import Path

import numpy as np

from . import model as m
from .data import DEFAULT_DATA, load_locations


def cmd_predict(args: argparse.Namespace) -> None:
    pipe = m.load(args.model)
    for name, (lat, lng) in zip(args.names, pipe.predict(args.names)):
        print(f"{name}\tlat: {lat:.5f}  lng: {lng:.5f}")


def cmd_train(args: argparse.Namespace) -> None:
    data = load_locations(args.data)
    print(f"Training on all {len(data.names)} locations (overfitting on purpose) ...")
    pipe = m.build_pipeline(hidden=args.hidden, max_iter=args.max_iter, seed=args.seed, verbose=args.verbose)
    pipe.fit(data.names, data.coords)
    m.save(pipe, args.model)
    print(f"Saved model to {args.model}")
    _report_fit(pipe, data)


def cmd_eval(args: argparse.Namespace) -> None:
    _report_fit(m.load(args.model), load_locations(args.data))


def _report_fit(pipe, data) -> None:
    """How well the real places are memorised (drift between prediction and truth)."""
    km = m.haversine_km(pipe.predict(data.names), data.coords)
    print(f"locations       = {len(km)}")
    print(f"sum of drifts   = {km.sum():.1f} km")
    print(f"mean drift      = {km.mean():.2f} km  (median {np.median(km):.2f} km)")


def cmd_cluster(args: argparse.Namespace) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        sys.exit("matplotlib missing: pip install 'dreamcity[plot]'")
    from sklearn.cluster import KMeans

    coords = load_locations(args.data).coords
    labels = KMeans(n_clusters=args.clusters, random_state=170, n_init="auto").fit_predict(coords)
    plt.scatter(coords[:, 1], coords[:, 0], c=labels, s=4)
    plt.title(f"German locations, {args.clusters} k-means clusters")
    plt.xlabel("lng")
    plt.ylabel("lat")
    out = Path(args.out or f"clustering_{args.clusters}.png")
    plt.savefig(out, dpi=150)
    print(f"Saved {out}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="dreamcity", description=__doc__)
    parser.add_argument("--model", type=Path, default=m.DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("predict", help="predict coordinates for one or more names")
    p.add_argument("names", nargs="+")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("train", help="train on all locations and save the model")
    p.add_argument("--hidden", type=int, default=100)
    p.add_argument("--max-iter", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("-v", "--verbose", action="store_true", help="print loss per epoch")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval", help="mean drift of the saved model on the real locations")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("cluster", help="k-means plot of the locations")
    p.add_argument("--clusters", type=int, default=16)
    p.add_argument("--out")
    p.set_defaults(func=cmd_cluster)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
