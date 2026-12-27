"""Draw results/leaderboard/cut-{light,dark}.svg: the share of answers that each model lost."""

from __future__ import annotations

import collections
import csv

from count import OUT

QUESTIONS, STEP, LAST = 1319, 2, 50          # percent per column; the last column is "50 or more"
W, H, LEFT, TOP, FLOOR = 760, 330, 52, 74, 272
STYLE = {  # surface, text, quiet text, grid, columns up to 10%, columns above 10%
    "light": ("#ffffff", "#191919", "#666666", "#e6e6e6", "#b9b9b9", "#257de0"),
    "dark": ("#0d1117", "#efefef", "#9c9c9c", "#30363d", "#5c6169", "#338ced"),
}


def shares() -> list[float]:
    with open(OUT / "models.csv", newline="") as f:
        return [100 * (int(r["cut"]) + int(r["seen"])) / QUESTIONS for r in csv.DictReader(f)
                if r["part"] == "main" and not r["skipped"]]


def draw(lost: list[float], style: str) -> str:
    back, ink, quiet, grid, low, high = STYLE[style]
    bins = collections.Counter(min(int(x // STEP), LAST // STEP) for x in lost)
    slot = (W - LEFT - 12) / (LAST // STEP + 1)
    above = sum(x > 10 for x in lost)

    def y(n):
        return FLOOR - (FLOOR - TOP) * n / 1200

    def text(x, at, words, color=quiet, size=12, anchor="start", weight=400):
        return (f'<text x="{x:.1f}" y="{at:.1f}" fill="{color}" font-size="{size}" '
                f'text-anchor="{anchor}" font-weight="{weight}">{words}</text>')

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" '
           f'height="{H}" role="img" font-family="system-ui, -apple-system, Segoe UI, sans-serif">',
           f"<title>{above:,} of {len(lost):,} models had more than 10% of their maths answers "
           "cut off by a colon</title>",
           f'<rect width="{W}" height="{H}" fill="{back}"/>',
           text(LEFT, 24, f"{100 * above / len(lost):.1f}% of the models had more than one maths "
                "answer in ten cut off", ink, 16, weight=600),
           text(LEFT, 44, f"{len(lost):,} models on the first Open LLM Leaderboard, by share of "
                "GSM8K answers stopped at a “:”")]
    for n in (400, 800, 1200):
        out += [f'<path d="M{LEFT} {y(n):.1f}H{W - 12}" stroke="{grid}"/>',
                text(LEFT - 8, y(n) + 4, f"{n:,}", anchor="end")]
    for b in range(LAST // STEP + 1):
        x, wide, tall = LEFT + b * slot + 1, slot - 2, FLOOR - y(bins[b])
        r = min(4, tall)
        color = high if b * STEP >= 10 else low
        out.append(f'<path fill="{color}" d="M{x:.1f} {FLOOR}v{-(tall - r):.1f}q0 {-r:.1f} {r:.1f} '
                   f'{-r:.1f}h{wide - 2 * r:.1f}q{r:.1f} 0 {r:.1f} {r:.1f}v{tall - r:.1f}z"/>')
    out.append(f'<line x1="{LEFT}" x2="{W - 12}" y1="{FLOOR}" y2="{FLOOR}" stroke="{quiet}"/>')
    for p in range(0, LAST, 10):
        out.append(text(LEFT + p / STEP * slot, FLOOR + 18, f"{p}%", anchor="middle"))
    out.append(text(LEFT + (LAST / STEP + .5) * slot, FLOOR + 18, "50%+", anchor="middle"))
    out.append(text(LEFT, FLOOR + 42, "Share of the 1,319 questions that were cut off. "
                    f"Each column spans {STEP} points; its height is the number of models."))
    edge = LEFT + 10 / STEP * slot
    out += [f'<rect x="{edge + 78:.1f}" y="{TOP + 82}" width="10" height="10" fill="{high}"/>',
            text(edge + 94, TOP + 91, f"{above:,} models were cut on more than 10%", ink, 13,
                 weight=600),
            text(edge + 94, TOP + 109, "A cut answer is a lost chance, not always a lost point.")]
    return "\n".join([*out, "</svg>\n"])


if __name__ == "__main__":
    found = shares()
    for name in STYLE:
        (OUT / f"cut-{name}.svg").write_text(draw(found, name))
