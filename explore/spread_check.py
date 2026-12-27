"""EXPLORATORY: which estimate of seed noise is least fooled by mistakes that make code unstable?"""

import json

import numpy as np

from axiom.verdicts import load

FLOOR = 0.004


def std(x):
    return float(np.std(x, ddof=1))


def mad(x):
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


OWN = {"std": std, "mad": mad, "smaller": lambda x: min(std(x), mad(x)),
       "mean of both": lambda x: (std(x) + mad(x)) / 2}


def pooled(x, sd, own):
    return max(FLOOR, float(np.sqrt((7 * OWN[own](np.array(x)) ** 2 + 4 * sd**2) / 11)))


def agrees(x, claim, sd, own):
    return abs(np.mean(x) - claim) <= 3 * pooled(x, sd, own) * np.sqrt(1 / 8 + 1 / 5)


def matters(before, after, claim, own):
    d = np.subtract(after, before)
    real = abs(d.mean()) > 3 * max(FLOOR, OWN[own](d)) / np.sqrt(len(d))
    return real and abs(np.mean(after) - claim) < abs(np.mean(before) - claim)


old = [r for f in ("day1", "dev2", "dev3") for r in load(f"data/{f}.jsonl")]
A = {f: [json.loads(x) for x in open(f"data/roundA/{f}.jsonl")] for f in ("first_judged", "judged")}
new = A["first_judged"] + A["judged"]
runs = [(r["results"]["RERUN"], r["claim"], r["claim_sd"], r["cause"]) for r in old]
names = {"seed_luck": "luck", "false_claim": "claim"}
runs = [(*x[:3], names.get(x[3], "setup")) for x in runs]
runs += [(r["diagnosis"]["runs"], r["claim"], r["claim_sd"],
          r["kind"] if r["kind"] in ("luck", "claim") else "setup" if "claim" not in r["kind"]
          else "both") for r in new]
print({k: sum(x[3] == k for x in runs) for k in ("luck", "claim", "setup")})
bugs = [r for r in new if r["kind"] == "bug" and r["diagnosis"]["repaired_runs"]]
print(len(bugs), "repaired bug cases (two draws of the same 24 mistakes)")
for own in OWN:
    ok = {k: np.mean([agrees(*x[:3], own) for x in runs if x[3] == k])
          for k in ("luck", "claim", "setup")}
    proven = np.mean([agrees(d["repaired_runs"], r["claim"], r["claim_sd"], own)
                      and matters(d["runs"], d["repaired_runs"], r["claim"], own)
                      for r in bugs for d in [r["diagnosis"]]])
    print(f"{own:13s} luck cleared {ok['luck']:.3f} | false claim cleared {ok['claim']:.3f} | "
          f"broken setup called luck {ok['setup']:.3f} | mistake proven {proven:.3f}")
