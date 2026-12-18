"""Build per-fold train recipes and test manifests from configs/splits.yaml.

Outputs (under MANIFEST_ROOT/<fold>/):
    train_recipe.json   list of train annotation files (SFT_ANNS) + resolved video root
    test_orig.jsonl     benchmark clips of the held-out games + Wukong, unmodified
    stats.json          clip/video counts per game

Game train files are written filtered per fold (train_<game>.jsonl): rows from mislabeled
subsets are dropped (streamduo.data.video_ids.MISLABELED_PREFIXES), and so is any row whose video is
content-identical to a test video of that fold. The Clean test setting is produced separately
by streamduo.data.clean.

    python -m streamduo.data.build_splits [--config configs/splits.yaml]
"""
import argparse
import collections
import json

import re

import yaml

from streamduo.data.games import AUX_TRAIN_ANNS, BENCH_FILES, GAMES
from streamduo.data.patterns import PATTERNS
from streamduo.data.video_ids import is_mislabeled, load as load_fingerprints
from streamduo.paths import BENCH_ANNS, BENCH_ROOT, MANIFEST_ROOT, REPO_ROOT, SFT_ANNS, SFT_ROOT

ALWAYS_TEST = ["black_myth_wukong"]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_bench():
    rows = read_jsonl(BENCH_ANNS / BENCH_FILES["main"]) + read_jsonl(BENCH_ANNS / BENCH_FILES["wukong"])
    rows = [r for r in rows if not is_mislabeled(r["video_path"])]
    for r in rows:
        r["video_abspath"] = str(BENCH_ROOT / r["video_path"])
    return rows


def filter_livecc(excluded_games, out_path):
    """LiveCC aux samples are YouTube clips; drop those whose title matches an excluded game."""
    pats = [re.compile(PATTERNS[g], re.I) for g in excluded_games]
    kept, dropped = [], 0
    for r in read_jsonl(SFT_ANNS / AUX_TRAIN_ANNS["livecc"]):
        title = r.get("metadata", {}).get("title", "")
        if any(p.search(title) for p in pats):
            dropped += 1
        else:
            kept.append(r)
    write_jsonl(out_path, kept)
    return dropped


def train_files(games, out, test_fps):
    """Per-game train files filtered for mislabeled rows and test-duplicate videos."""
    files, removed = [], collections.Counter()
    fps = load_fingerprints()
    for name in sorted(games):
        ann = GAMES[name].train_ann
        if ann is None:
            continue
        kept = []
        for r in read_jsonl(SFT_ANNS / ann):
            if is_mislabeled(r["video_path"]):
                removed["mislabeled"] += 1
            elif fps.get(r["video_path"]) in test_fps:
                removed["dup_of_test"] += 1
            else:
                kept.append(r)
        path = out / f"train_{name}.jsonl"
        write_jsonl(path, kept)
        files.append(str(path))
    excluded = [g for g in GAMES if g not in games]
    livecc = out / "livecc_filtered_train.jsonl"
    dropped = filter_livecc(excluded, livecc)
    files.append(str(livecc))
    files += [str(SFT_ANNS / f) for k, f in AUX_TRAIN_ANNS.items() if k != "livecc"]
    return files, dropped, dict(removed)


def build(name, train_games, test_games, bench, out_root, allow_overlap=False):
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    overlap = set(train_games) & set(test_games)
    assert allow_overlap or not overlap, f"{name}: games in both train and test: {overlap}"

    test = [r for r in bench if r["metadata"]["dataset_name"] in test_games]
    fps = load_fingerprints()
    test_fps = {fps[r["video_path"]] for r in test}
    files, livecc_dropped, removed = train_files(train_games, out, test_fps)
    recipe = {
        "fold": name,
        "train_games": sorted(train_games),
        "test_games": sorted(test_games),
        "video_root": str(SFT_ROOT),
        "files": files,
        "livecc_dropped_for_excluded_games": livecc_dropped,
        "game_rows_removed": removed,
    }
    (out / "train_recipe.json").write_text(json.dumps(recipe, indent=2))

    write_jsonl(out / "test_orig.jsonl", test)

    clips = collections.Counter(r["metadata"]["dataset_name"] for r in test)
    vids = collections.defaultdict(set)
    for r in test:
        vids[r["metadata"]["dataset_name"]].add(r["video_path"])
    stats = {
        "train_games": recipe["train_games"],
        "test_clips": dict(clips),
        "test_videos": {k: len(v) for k, v in vids.items()},
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"{name:10s} train={len(train_games):2d} games  livecc_dropped={livecc_dropped:3d}  "
          f"removed={removed}  test={dict(clips)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "splits.yaml"))
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    bench = load_bench()
    trainable = [n for n, g in GAMES.items() if g.train_ann is not None]

    for fold, spec in cfg["folds"].items():
        heldout = spec["heldout"]
        unknown = set(heldout) - set(GAMES)
        assert not unknown, f"{fold}: unknown games {unknown}"
        train_games = [g for g in trainable if g not in heldout]
        # The "all" fold tests on every game (paper reproduction), otherwise held-out + Wukong.
        test_games = list(GAMES) if not heldout else heldout + ALWAYS_TEST
        build(fold, train_games, test_games, bench, MANIFEST_ROOT, allow_overlap=not heldout)

    for name, src in cfg.get("single_source", {}).items():
        others = [g for g in GAMES if g != src]
        build(name, [src], others, bench, MANIFEST_ROOT)

    sc = cfg["scaling"]
    base_test = cfg["folds"][sc["base_fold"]]["heldout"] + ALWAYS_TEST
    for tag, games in sc["subsets"].items():
        build(f"{sc['base_fold']}_{tag}", games, base_test, bench, MANIFEST_ROOT)


if __name__ == "__main__":
    main()
