"""Replay Experiment 03 in isolation. The published study and its lock are read-only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
MNIST = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
EXPECTED = {
    # validation errors, test errors, scalar operations, packed bytes
    "shrink_160_int": (49, 88, 12618, 5576),
    "cnn": (48, 97, 361033, 57640),
}


def check_file(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"SHA-256 mismatch for {path}. Check the source, package versions "
                         "and CPU/BLAS settings in REPRODUCE.md.")


def prepare(hashes):
    for name, expected in hashes.items():
        if not name.startswith(("results/", "models/")):
            check_file(ROOT / name, expected)
    (ROOT / "runs").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="rebuild-", dir=ROOT / "runs"))
    print("Working directory", out, flush=True)
    for pattern in ("*.py", "*.hpp", "*.cpp", "train.sh", "PROTOCOL.md", "protocol.sha256"):
        for f in ROOT.glob(pattern):
            shutil.copyfile(f, out / f.name)
    for directory in ("models", "results", "runs"):
        (out / directory).mkdir()
    os.environ.update(OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", OMP_NUM_THREADS="2",
                      MNIST_PREVIOUS=str(out / "prior"), PYTHON=sys.executable)
    os.chdir(ROOT)
    from data import data
    archive = data().resolve()
    check_file(archive, MNIST)
    (out / "runs/mnist.npz").symlink_to(archive)
    usps = ROOT / "runs/usps.t.bz2"
    if usps.is_file():
        (out / "runs/usps.t.bz2").symlink_to(usps)
    os.chdir(out)
    return out


def train_selected(compare):
    import export
    import pairs
    from data import train, N
    pairs.x, pairs.y = train()
    pairs.grow("shrink", dict(h=6, w=4), [0, 64, 160], gain=.5, scale=.5)
    export.images, export.labels = pairs.x[N:], pairs.y[N:]
    export.records = []
    # The general exporter also reads the unused class-specific search log.
    Path("results/sparse.jsonl").touch()
    export.math_model("shrink_160", integer=True)
    if compare:
        import torch
        from nets import learn
        torch.set_num_threads(3)
        learn(pairs.x, pairs.y, "cnn", 17, .009, .2)
        torch.set_num_threads(2)
        export.neural(export.rows("nets")[0])
    return export.records


def verify_selected(records, hashes, cpu):
    import numpy as np
    from evaluate import paired, timing
    from native import Bench

    for row in records:
        name = f"models/{row['id']}.dat"
        check_file(Path(name), hashes[name])
        if (ROOT / name).exists():
            check_file(ROOT / name, hashes[name])
    subprocess.run([sys.executable, "verify.py"], check=True)
    bench = Bench(records, both=True)
    os.sched_setaffinity(0, {cpu})
    # Test members are accessed only after source, models and archive are checked.
    with np.load("runs/mnist.npz") as archive:
        images, labels = archive["x_test"], archive["y_test"]
    if images.shape != (10000, 28, 28) or labels.shape != (10000,):
        raise ValueError("Unexpected MNIST test split")
    times = timing(bench, images)
    correct = {}
    for row in records:
        key = row["id"]
        predictions = bench.classify(row, images)
        np.testing.assert_array_equal(predictions, bench.classify(row, images, portable=True))
        if key == "shrink_160_int":
            cli = subprocess.check_output(["runs/digit-fast", "models/shrink_160_int.dat"],
                                          input=images.tobytes())
            np.testing.assert_array_equal(predictions, np.fromstring(cli, sep=" ", dtype=int))
        correct[key] = predictions == labels
        errors = int((~correct[key]).sum())
        actual = row["val_errors"], errors, row["ops"]["total"], row["bytes"]
        if actual != EXPECTED[key]:
            raise SystemExit(f"{key} differs from the study: {actual} vs {EXPECTED[key]}")
        print(f"{key}  {len(labels)-errors}/10000 ({100-errors/100:.2f}%)  "
              f"{row['bytes']:,} B  {row['ops']['total']:,} ops  "
              f"median {times[key]['median']/1000:.3f} µs on CPU {cpu}")
    if "cnn" in correct:
        diff = paired(correct["shrink_160_int"], correct["cnn"])
        if (diff["wins"], diff["losses"]) != (59, 50):
            raise SystemExit("Unexpected paired predictions")
        print("shrink_160_int vs cnn", diff)
    (ROOT / "models").mkdir(exist_ok=True)
    for key in correct:
        path = Path(f"models/{key}.dat")
        if not (ROOT / path).exists():
            shutil.copyfile(path, ROOT / path)
    print("Verified packed weights and official test results.")


def full_replay(out, hashes, cpu):
    # Refit historical comparators locally. Only these fits used four threads.
    subprocess.run([sys.executable, "baselines.py"], check=True,
                   env=dict(os.environ, OPENBLAS_NUM_THREADS="4"))
    # The historical recipe assumed the old checkout layout. Reuse its stages
    # after the directory setup and include train.sh in the independent lock.
    if cpu != 6:
        source = Path("native.py")
        source.write_text(source.read_text().replace("CPU=6", f"CPU={cpu}"))
        print(f"CPU 6 unavailable. Recording CPU {cpu} in this independent replay.")
    recipe = Path("train.sh").read_text()
    stages = recipe[recipe.index("export OPENBLAS"):]
    subprocess.run(["bash", "-eu", "-o", "pipefail", "-c", stages],
                   env=dict(os.environ, work=str(out)), check=True)
    frozen = json.loads(Path("freeze.json").read_text())
    original = {k: v for k, v in hashes.items() if k.endswith(".dat")}
    changed = [k for k, v in original.items() if frozen["sha256"].get(k) != v]
    print(f"Packed models matching the study: {len(original) - len(changed)}/{len(original)}",
          "Differences:", changed, flush=True)
    for script in ("evaluate.py", "analyze.py"):
        subprocess.run([sys.executable, script], check=True)
    print("Independent selection:", frozen["primary"], "Results:", out / "results")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--compare", action="store_true", help="also retrain and score the seed-17 CNN")
    group.add_argument("--all", action="store_true", help="repeat the entire search and evaluation")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without -O. The study uses assertions for validation.")
    hashes = json.loads((ROOT / "freeze.json").read_text())["sha256"]
    out = prepare(hashes)
    allowed = os.sched_getaffinity(0)
    cpu = 6 if 6 in allowed else min(allowed)
    if args.all:
        full_replay(out, hashes, cpu)
    else:
        verify_selected(train_selected(args.compare), hashes, cpu)


if __name__ == "__main__":
    main()
