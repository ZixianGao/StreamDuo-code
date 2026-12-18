"""Content fingerprints for videos, to catch duplicated/mislabeled files across games and splits.

Found in the Proact-VL release (2026-10-09): every Streetfighter6/videos/ewc2025/*.mp4 is
byte-identical to Starcraft2/videos/ewc2025/*.mp4, and their annotations are StarCraft II
commentary; some files also appear twice under different names (e.g. SC2 ewc2025_38 == _39,
one in train, one in test). Fingerprint = size + sha1 of the first 4 MB.

    python -m streamduo.data.video_ids     # writes DATA_ROOT/video_fingerprints.json
"""
import hashlib
import json

from streamduo.paths import BENCH_ROOT, DATA_ROOT, SFT_ROOT

FP_PATH = DATA_ROOT / "video_fingerprints.json"
HEAD_BYTES = 4 * 1024 * 1024

# Annotation rows to drop everywhere: mislabeled subsets (path prefix relative to DATA/).
MISLABELED_PREFIXES = ["game_commentary/Streetfighter6/videos/ewc2025/"]


def fingerprint(path):
    with open(path, "rb") as f:
        head = f.read(HEAD_BYTES)
    return f"{path.stat().st_size}-{hashlib.sha1(head).hexdigest()[:16]}"


def build():
    fps = {}
    for root in (SFT_ROOT, BENCH_ROOT):
        for p in sorted((root / "game_commentary").rglob("*.mp4")):
            rel = str(p.relative_to(root))
            fp = fingerprint(p)
            prev = fps.get(rel)
            assert prev is None or prev == fp, f"same path, different content: {rel}"
            fps[rel] = fp
    FP_PATH.write_text(json.dumps(fps, indent=1))
    groups = {}
    for rel, fp in fps.items():
        groups.setdefault(fp, []).append(rel)
    dups = [g for g in groups.values() if len(g) > 1]
    print(f"{len(fps)} videos, {len(dups)} duplicate groups")
    return fps


def load():
    return json.loads(FP_PATH.read_text()) if FP_PATH.exists() else build()


def is_mislabeled(video_path):
    return any(video_path.startswith(p) for p in MISLABELED_PREFIXES)


if __name__ == "__main__":
    build()
