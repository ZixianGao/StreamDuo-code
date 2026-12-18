"""Registry of games in the Proact-VL Live Gaming data.

`dataset_name` matches `metadata.dataset_name` in the annotation files.
`mode` matches `metadata.tag` in LiveGamingBenchmark.
`source` is how the footage was produced: tournament broadcast vs. walkthrough.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Game:
    dataset_name: str
    title: str
    mode: str          # "solo" | "multi" | "guidance"
    source: str        # "tournament" | "walkthrough"
    release: str       # first release date (YYYY-MM-DD), for familiarity analysis
    train_ann: str | None  # file under SFT_ANNS; None if no released train split


GAMES = {
    g.dataset_name: g
    for g in [
        Game("baldurs_gate_3", "Baldur's Gate 3", "solo", "walkthrough", "2023-08-03",
             "baldurs_gate_3_final_train.jsonl"),
        Game("csgo", "Counter-Strike (CS:GO / CS2)", "multi", "tournament", "2012-08-21",
             "csgo_final_train.jsonl"),
        Game("cyberpunk_2077", "Cyberpunk 2077", "solo", "walkthrough", "2020-12-10",
             "cyberpunk_2077_final_train.jsonl"),
        Game("elden_ring", "Elden Ring", "solo", "walkthrough", "2022-02-25",
             "elden_ring_final_train.jsonl"),
        Game("lol", "League of Legends", "multi", "tournament", "2009-10-27",
             "lol_final_train.jsonl"),
        Game("minecraft", "Minecraft", "guidance", "walkthrough", "2011-11-18",
             "minecraft_final_train.jsonl"),
        Game("starcraft2", "StarCraft II", "solo", "tournament", "2010-07-27",
             "starcraft2_final_train.jsonl"),
        Game("streetfighter6", "Street Fighter 6", "multi", "tournament", "2023-06-02",
             "streetfighter6_final_train.jsonl"),
        Game("tears_of_the_kingdom", "The Legend of Zelda: Tears of the Kingdom", "solo",
             "walkthrough", "2023-05-12", "tears_of_the_kingdom_final_train.jsonl"),
        Game("yu_gi_oh", "Yu-Gi-Oh! Trading Card Game", "multi", "tournament", "1999-03-01",
             "yu_gi_oh_final_train.jsonl"),
        # Train data exists only as raw per-video transcripts (raw/train); see build_splits.
        Game("black_myth_wukong", "Black Myth: Wukong", "solo", "walkthrough", "2024-08-20", None),
    ]
}

# Non-game data that Proact-VL mixes into training; always kept in train.
AUX_TRAIN_ANNS = {
    "livecc": "livecc_final_train.jsonl",
    "ego4d_goal_step": "ego4d_final_train.jsonl",
}

# Benchmark file per test pool.
BENCH_FILES = {"main": "main_games.jsonl", "wukong": "wukong.jsonl", "ego4d": "ego4d.jsonl"}
