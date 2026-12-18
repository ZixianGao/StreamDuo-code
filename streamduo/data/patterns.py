"""Case-insensitive YouTube-title patterns per game, used for contamination checks
and for filtering the LiveCC aux training data per fold."""

# Proact-VL games first, then Fresh-Games candidates.
PATTERNS = {
    "baldurs_gate_3": r"baldur'?s gate|\bbg3\b",
    "csgo": r"counter[- ]?strike|\bcs:?go\b|\bcs2\b",
    "cyberpunk_2077": r"cyberpunk",
    "elden_ring": r"elden ring",
    "lol": r"league of legends|\blol\b.*(worlds|msi|lck|lpl|lec)|\b(lck|lpl|lec)\b",
    "minecraft": r"minecraft",
    "starcraft2": r"starcraft|\bsc2\b",
    "streetfighter6": r"street fighter|\bsf6\b",
    "tears_of_the_kingdom": r"tears of the kingdom|\btotk\b|zelda",
    "yu_gi_oh": r"yu-?gi-?oh",
    "black_myth_wukong": r"black myth|wukong",
    # Fresh-Games candidates (released 2025+; expected ~0 hits)
    "fresh:silksong": r"silksong",
    "fresh:ghost_of_yotei": r"ghost of y[oō]tei",
    "fresh:battlefield_6": r"battlefield 6",
    "fresh:expedition_33": r"expedition 33|clair obscur",
    "fresh:nightreign": r"nightreign",
    "fresh:monster_hunter_wilds": r"monster hunter wilds",
    "fresh:kcd2": r"kingdom come.*(ii|2)",
    "fresh:split_fiction": r"split fiction",
    "fresh:marvel_rivals": r"marvel rivals",
}

