"""Build the "Clean" test setting.

Proact-VL test inputs leak game knowledge through three fields; the Clean setting removes it:
  * active_speaker.persona  -> LLM rewrite that keeps style, drops game-specific names/jargon
  * history                 -> dropped (clip eval has no model-generated history to substitute)
  * partner lines (role=user, co-commentary) -> proper nouns / game terms masked with
    typed placeholders ([PLAYER], [CHARACTER], ...), or the multi-commentator clips dropped

Target lines (role=assistant) are never modified.

    python -m streamduo.data.clean --fold F1 [--partner mask|drop_multi|keep]

Writes MANIFEST_ROOT/<fold>/test_clean.jsonl plus clean_report.json (removed terms, failures).
"""
import argparse
import collections
import json
import re

from streamduo.llm import LLM
from streamduo.paths import MANIFEST_ROOT

PERSONA_PROMPT = """You are preparing an evaluation where a commentary model must NOT receive any \
game-specific knowledge from its inputs.

Below is a commentator persona description. Rewrite it so that it keeps ONLY game-agnostic style \
information (tone, energy, humour, pacing, how analytical vs. emotional, how they address the audience, \
generic phrasing habits). Remove EVERY game-specific detail: the game's title or franchise, characters, \
bosses, items, abilities, weapons, cards, maps, locations, factions, teams, players, tournaments, \
in-game mechanics or jargon names, story references, and quoted example phrases containing such terms. \
Replace them with generic wording (e.g. "uses game terminology" instead of listing terms). \
Keep the same overall structure and roughly the same length.

Return JSON: {{"persona": "<rewritten persona>", "removed_terms": ["<each specific term you removed>"]}}

Persona:
<<<
{persona}
>>>"""

MASK_PROMPT = """The text below is live commentary from a co-commentator of the game "{game}". \
List every game-specific proper noun or term in it that would leak game knowledge, with a type: \
PLAYER (real people/players/casters), TEAM, CHARACTER (heroes, champions, agents, fighters, NPCs, \
bosses, units), ITEM (items, weapons, cards, equipment), ABILITY (skills, moves, spells, combos), \
LOCATION (maps, areas, lanes, sites, regions), EVENT (tournaments, leagues), TERM (other \
game-specific mechanics/jargon, e.g. "Baron", "eco round", "Drive Rush"). \
Do NOT list generic words (kill, round, lead, damage, health, fight, team fight). \
Copy each term exactly as it appears in the text (including possessives' base form).

Return JSON: {{"terms": [{{"text": "<exact term>", "type": "<TYPE>"}}, ...]}}

Text:
{text}"""

PLACEHOLDER_RE = re.compile(r"\[(PLAYER|TEAM|CHARACTER|ITEM|ABILITY|LOCATION|EVENT|TERM)\]")


def persona_text(p):
    return p if isinstance(p, str) else "\n".join(map(str, p))


TYPES = {"PLAYER", "TEAM", "CHARACTER", "ITEM", "ABILITY", "LOCATION", "EVENT", "TERM"}


def clean_persona(llm, persona):
    out = llm.chat_json([{"role": "user", "content": PERSONA_PROMPT.format(persona=persona)}],
                        max_tokens=1500)
    return {"persona": out["persona"], "removed_terms": [t for t in out.get("removed_terms", []) if t]}


def apply_mask(lines, terms):
    """Replace terms (longest first, word-bounded, case-insensitive), also when a term is split
    across the 1-second line boundaries: the placeholder goes on the line where the term starts,
    and the number of lines is preserved."""
    terms = sorted({(t["text"].strip(), t["type"]) for t in terms
                    if t.get("text") and t.get("type") in TYPES and len(t["text"].strip()) >= 2},
                   key=lambda x: -len(x[0]))
    joined = "\n".join(lines)
    for text, typ in terms:
        pattern = r"\s+".join(re.escape(w) for w in text.split())
        joined = re.sub(rf"(?<!\w){pattern}(?!\w)",
                        lambda m: f"[{typ}]" + "\n" * m.group(0).count("\n"), joined, flags=re.I)
    out = joined.split("\n")
    assert len(out) == len(lines)
    return [l.strip() for l in out]


ONTOLOGY_MASK_TYPES = {"PLAYER", "TEAM", "CHARACTER", "ITEM", "ABILITY", "LOCATION", "EVENT"}


def mask_lines(llm, game, lines, matcher=None):
    """LLM-listed terms plus typed gold-ontology entities (eval-side only) are masked.
    Terms spanning a 1-second line break can stay partially unmasked; the residual check reports them."""
    out = llm.chat_json(
        [{"role": "user", "content": MASK_PROMPT.format(game=game, text=" ".join(lines))}],
        max_tokens=2048,
    )
    terms = list(out.get("terms", []))
    if matcher is not None:
        terms += [{"text": e["name"], "type": e["type"]} for e in matcher.find(" ".join(lines))
                  if e["type"] in ONTOLOGY_MASK_TYPES]
    return apply_mask(lines, terms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True)
    ap.add_argument("--partner", default="mask", choices=["mask", "drop_multi", "keep"])
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    from streamduo.data.games import GAMES

    fold_dir = MANIFEST_ROOT / args.fold
    rows = [json.loads(l) for l in open(fold_dir / "test_orig.jsonl")]
    llm = LLM()

    personas = sorted({persona_text(r["active_speaker"]["persona"]) for r in rows})
    cleaned = dict(zip(personas, llm.map(clean_persona, personas, args.workers, "persona")))

    report = {"partner_mode": args.partner, "mask_failures": [],
              "removed_terms": sorted({t for c in cleaned.values() for t in c["removed_terms"]})}

    if args.partner == "drop_multi":
        rows = [r for r in rows if GAMES[r["metadata"]["dataset_name"]].mode != "multi"]

    # Partner commentary lines have "text"; guidance-mode user turns are player queries ("query"),
    # which are part of the task input and are kept as-is.
    def is_partner(a):
        return a["role"] == "user" and "text" in a

    need_mask = [i for i, r in enumerate(rows)
                 if args.partner == "mask" and any(is_partner(a) for a in r["annotations"])]

    from streamduo.wiki.ontology import EntityMatcher

    def _matcher(g):
        try:
            return EntityMatcher.for_game(g)
        except FileNotFoundError:
            return None

    mask_matchers = {g: _matcher(g) for g in {rows[i]["metadata"]["dataset_name"] for i in need_mask}}

    def _mask(llm_, i):
        r = rows[i]
        g = r["metadata"]["dataset_name"]
        user_idx = [j for j, a in enumerate(r["annotations"]) if is_partner(a)]
        lines = [r["annotations"][j]["text"] for j in user_idx]
        return i, user_idx, mask_lines(llm_, GAMES[g].title, lines, mask_matchers[g])

    masked = {}
    for i, idx, m in llm.map(_mask, need_mask, args.workers, "partner"):
        masked[i] = (idx, m)

    out_rows = []
    for i, r in enumerate(rows):
        r = json.loads(json.dumps(r))  # deep copy
        r["active_speaker"]["persona_orig"] = r["active_speaker"]["persona"]
        r["active_speaker"]["persona"] = cleaned[persona_text(r["active_speaker"]["persona"])]["persona"]
        r["history_orig"] = r.get("history", "")
        r["history"] = ""
        if i in masked:
            user_idx, m = masked[i]
            if m is None:
                # Masking failed validation: drop partner lines rather than leak them.
                report["mask_failures"].append(r["video_path"] + f"@{r['video_begin']}")
                r["annotations"] = [a for a in r["annotations"] if not is_partner(a)]
            else:
                for j, t in zip(user_idx, m):
                    r["annotations"][j]["text_orig"] = r["annotations"][j]["text"]
                    r["annotations"][j]["text"] = t
        r["setting"] = "clean"
        out_rows.append(r)

    # Residual check: game-specific ontology entities still present in the cleaned inputs.
    from streamduo.wiki.ontology import EntityMatcher
    matchers, residual = {}, collections.Counter()
    for r in out_rows:
        g = r["metadata"]["dataset_name"]
        if g not in matchers:
            try:
                matchers[g] = EntityMatcher.for_game(g)
            except FileNotFoundError:
                matchers[g] = None
        m = matchers[g]
        if m is None:
            continue
        inputs = r["active_speaker"]["persona"] + " " + " ".join(
            a["text"] for a in r["annotations"] if is_partner(a))
        for e in m.find(inputs):
            residual[(g, e["name"])] += 1
    report["residual_entities"] = {f"{g}:{n}": c for (g, n), c in residual.most_common(50)}
    report["n_residual_mentions"] = sum(residual.values())

    with open(fold_dir / "test_clean.jsonl", "w") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report["n_rows"] = len(out_rows)
    report["n_masked_clips"] = len(masked)
    report["n_placeholders"] = sum(
        len(PLACEHOLDER_RE.findall(a["text"])) for r in out_rows for a in r["annotations"] if is_partner(a)
    )
    (fold_dir / "clean_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    summary = {k: report[k] for k in ("n_rows", "n_masked_clips", "n_placeholders", "n_residual_mentions")}
    summary["n_mask_failures"] = len(report["mask_failures"])
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
