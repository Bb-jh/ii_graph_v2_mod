"""Shared stage entry point with config-aware, atomic completion markers."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys

import yaml
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
STAGES = {
    "prepare_data": ("data.prepare", (), ("events.json", "content.npz", "data_audit.json")),
    "build_teacher": ("teacher.build", ("prepare_data",), ("tree.json", "item_paths.json", "teacher_summary.json")),
    "train_tokenizer": ("tokenizer.train", ("build_teacher",), ("tokenizer.pt", "tokenizer_log.json")),
    "generate_sid": ("sid.generate", ("train_tokenizer",), ("item2sid.json", "collisions.json")),
    "train_recommender": ("recommender.train", ("generate_sid",), ("recommender.pt", "recommender_log.json")),
    "evaluate": ("recommender.evaluate", ("train_recommender",), ("metrics.json",)),
}


def merge(base, overrides):
    for key, value in overrides.items():
        base[key] = merge(base[key], value) if isinstance(base.get(key), dict) and isinstance(value, dict) else value
    return base


def config(path):
    values = yaml.safe_load(path.read_text())
    parent = values.pop("extends", None)
    return merge(config(path.parent / parent), values) if parent else values


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    temporary.replace(path)


def ready(out, stage):
    return (out / f".{stage}.done").exists() and all(
        (out / name).is_file() for name in STAGES[stage][2]
    )


def run(stage):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--gpu", type=int, help="CUDA index. Default is CPU.")
    args = parser.parse_args()
    cfg = config(args.config)
    out = ROOT / cfg["results_dir"] / cfg["dataset"] / cfg["run"]
    out.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (out / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        snapshot = out / "config.yaml"
        resolved = yaml.safe_dump(cfg)
        if snapshot.exists() and snapshot.read_text() != resolved:
            raise ValueError(f"Config changed for {out}; use a new run name.")
        module, dependencies, _ = STAGES[stage]
        for dependency in dependencies:
            if not ready(out, dependency):
                raise FileNotFoundError(f"Run {dependency} first.")
        if ready(out, stage):
            print(f"{stage}: already complete ({out})")
            return
        # Rebuilding an incomplete stage also invalidates downstream outputs.
        for downstream in list(STAGES)[list(STAGES).index(stage):]:
            (out / f".{downstream}.done").unlink(missing_ok=True)
        snapshot.write_text(resolved)
        device = "cpu" if args.gpu is None else f"cuda:{args.gpu}"
        os.environ["OMP_NUM_THREADS"] = str(cfg["threads"])
        with threadpool_limits(limits=cfg["threads"]):
            importlib.import_module(module).execute(cfg, out, device)
        (out / f".{stage}.done").touch()
        print(f"{stage}: complete ({out})")
