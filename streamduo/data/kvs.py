"""Label ground-truth commentary utterances as V / K / S.

  V (visual):    describes what is visible / happening, needs no game-specific knowledge
  K (knowledge): needs game-specific knowledge (names, rules, mechanics, lore, players, strategy)
  S (social):    audience interaction, emotion, filler, off-topic

Utterances = maximal runs of consecutive 1-second assistant segments in a clip.
Writes MANIFEST_ROOT/<fold>/kvs_labels.jsonl, one line per utterance:
    {key, game, start, end, text, label}
where key = "<video_path>@<video_begin>" identifies the clip.

    python -m streamduo.data.kvs --fold all
"""
import argparse
import collections
import json

from streamduo.data.games import GAMES
from streamduo.llm import LLM
from streamduo.paths import MANIFEST_ROOT

PROMPT = """You are annotating live commentary of the game "{game}". For each numbered utterance, \
decide what a commentator needs in order to say it:
V = only what is visible on screen or generic gaming language (e.g. "he's running away", "big hit there");
K = game-specific knowledge: names of characters/items/abilities/places/players/teams, rules, \
mechanics, strategy, lore, history (e.g. "that's Malenia's Waterfowl Dance", "Baron gives them the push");
S = audience interaction, emotion, filler, or off-topic talk (e.g. "thanks for the follow", "oh my god").
If an utterance mixes V and K, choose K.

{utts}

Return JSON: {{"labels": ["V"|"K"|"S", ...]}} with exactly {n} labels in order."""


def utterances(row):
    segs = sorted((a for a in row["annotations"] if a["role"] == "assistant" and a.get("text")),
                  key=lambda a: a["start"])
    out = []
    for a in segs:
        if out and a["start"] <= out[-1]["end"]:
            out[-1]["end"] = a["end"]
            out[-1]["text"] += " " + a["text"]
        else:
            out.append({"start": a["start"], "end": a["end"], "text": a["text"]})
    return out


def label_clip(llm, row):
    utts = utterances(row)
    if not utts:
        return row, []
    game = GAMES[row["metadata"]["dataset_name"]].title
    listing = "\n".join(f"{i + 1}. {u['text']}" for i, u in enumerate(utts))
    labels = []
    for _ in range(2):
        out = llm.chat_json([{"role": "user", "content": PROMPT.format(game=game, utts=listing, n=len(utts))}],
                            max_tokens=1024)
        labels = [l if l in ("V", "K", "S") else None for l in out.get("labels", [])]
        if len(labels) == len(utts):
            break
    if len(labels) != len(utts):
        labels = [None] * len(utts)
    return row, [dict(u, label=l) for u, l in zip(utts, labels)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default="all")
    ap.add_argument("--workers", type=int, default=64)
    args = ap.parse_args()
    fold_dir = MANIFEST_ROOT / args.fold
    rows = [json.loads(l) for l in open(fold_dir / "test_orig.jsonl")]
    llm = LLM()
    stats = collections.defaultdict(collections.Counter)
    with open(fold_dir / "kvs_labels.jsonl", "w") as f:
        for row, utts in llm.map(label_clip, rows, args.workers, "kvs"):
            game = row["metadata"]["dataset_name"]
            for u in utts:
                stats[game][u["label"]] += 1
                f.write(json.dumps({"key": f"{row['video_path']}@{row['video_begin']}", "game": game,
                                    **u}, ensure_ascii=False) + "\n")
    summary = {}
    for g, c in sorted(stats.items()):
        tot = sum(c.values())
        summary[g] = {k: round(c[k] / tot, 3) for k in ("V", "K", "S", None)} | {"n": tot}
        print(f"{g:22s} n={tot:5d} " + " ".join(f"{k}={c[k] / tot:.2f}" for k in ("V", "K", "S", None)))
    (fold_dir / "kvs_summary.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
