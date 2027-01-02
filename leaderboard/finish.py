"""Let a model finish the answers that the leaderboard cut off at ":".

    finish.py MODEL_ON_THE_LEADERBOARD PATH_OR_NAME [most] [at once]

It gets the exact tokens that the leaderboard gave it plus its own tokens up to and including the
":", and goes on without that stop, up to the same limit of 256 tokens in all. The leaderboard's own
pattern grades the result. As a control it also answers some uncut questions from the start, which
shows how far this copy of the model agrees with the leaderboard's copy. Needs mlx-lm (a Mac).
"""

from __future__ import annotations

import json
import random
import sys
import urllib.parse

import pyarrow.parquet as pq
import regrade

from axiom import parquet

NEXT = ("Question:", "Question")     # the stops that stay
MEMORY = 3 << 30                     # bytes. Without a limit, long prompts fill a small laptop


def rows(name: str, when: str) -> list[dict]:
    path = urllib.parse.quote(f"details_harness|gsm8k|5_{when}.parquet")
    url = f"{regrade.HUB}/datasets/{regrade.OWNER}/details_{name}/resolve/main/{when}/{path}"
    file = pq.ParquetFile(parquet.Remote(url))
    want = ["example", "input_tokens", "cont_tokens", "predictions"]
    return file.read(columns=want, use_threads=False).to_pylist()


def until(text: str) -> str:
    for stop in NEXT:
        text = text.split(stop)[0]
    return text


def start(tokens: list[int], decode) -> list[int]:
    """The model's own tokens up to and including the first ":"."""
    low, high = 1, len(tokens)
    while low < high:                # the ":" is in every text from some length on
        half = (low + high) // 2
        if ":" in decode(tokens[:half]):
            high = half
        else:
            low = half + 1
    return tokens[:low]


def rule_out_broken_words(net) -> int:
    """Some old 4-bit copies have no valid numbers for reserved words that no text contains. One NaN
    among the word scores makes every next word `<unk>`, so these words are never chosen."""
    import mlx.core as mx
    import mlx.nn as nn
    head = getattr(net, "lm_head", None)
    if not isinstance(head, nn.QuantizedLinear):
        return 0
    whole = mx.isfinite(head.scales).all(1) & mx.isfinite(head.biases).all(1)
    broken = int((~whole).sum())

    class Valid(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = head

        def __call__(self, x):
            return mx.where(whole, self.head(x), -mx.inf)

    if broken:
        net.lm_head = Valid()
    return broken


def main(name: str, source: str, most: int = 48, at_once: int = 2) -> None:
    import mlx.core as mx
    from mlx_lm import batch_generate, load
    mx.set_memory_limit(MEMORY)
    mx.set_cache_limit(MEMORY // 8)
    done = json.loads((regrade.WORK / "models" / f"{name}.json").read_text())
    gold = {r["question"]: r["answer"].split("#### ")[1].replace(",", "").strip()
            for r in pq.read_table(regrade.WORK / "gsm8k_test.parquet").to_pylist()}
    asked, pick = rows(name, done["run"]), random.Random(0)
    cut = [i for i, k in enumerate(done["each"]) if k in "CS"]
    whole = [i for i, k in enumerate(done["each"]) if k in "RwF"]
    total = len(cut)
    cut = sorted(pick.sample(cut, min(most, len(cut))))
    whole = sorted(pick.sample(whole, min(most // 2, len(whole))))
    net, words = load(source)
    broken = rule_out_broken_words(net)
    for t in set(asked[0]["input_tokens"][0]):       # stop where the next question begins
        if words.decode([t]).strip() == "Question":
            words.add_eos_token(t)
    begin = {i: start(asked[i]["cont_tokens"][0], words.decode) for i in cut}
    begin |= {i: [] for i in whole}
    given = [asked[i]["input_tokens"][0] + begin[i] for i in begin]
    made = batch_generate(net, words, given,
                          max_tokens=[max(1, regrade.LONGEST - len(b)) for b in begin.values()],
                          completion_batch_size=at_once, prefill_batch_size=1,
                          return_token_ids=True)
    text = {i: until(words.decode(begin[i] + list(t))) for i, t in zip(begin, made.token_ids)}
    right = {i: regrade.official(text[i], gold[asked[i]["example"]]) for i in begin}
    before = {i: done["each"][i] == "R" for i in whole}
    out = {"model": name, "source": source, "official score": done["score"], "cut": total,
           "finished": len(cut), "now right": sum(right[i] for i in cut),
           "control": len(whole), "control same verdict": sum(right[i] == before[i] for i in whole),
           "control right before": sum(before.values()),
           "control right now": sum(right[i] for i in whole), "words ruled out": broken}
    folder = regrade.WORK / "finished"
    folder.mkdir(exist_ok=True)
    answers = [{"question": i, "kept": asked[i]["predictions"][0], "text": text[i],
                "right": right[i]} for i in begin]
    (folder / f"{name}.json").write_text(json.dumps(out | {"answers": answers}, indent=1))
    print(out, f"most memory {mx.get_peak_memory() / 2**30:.1f} GB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:5]))
