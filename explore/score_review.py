"""EXPLORATORY: reading the code versus probing it, on the same 36 stripped pipelines."""

import json
import sys

key = json.load(open("results/code_review/key.json"))
probe = json.load(open("results/code_review/probes.json"))
for path in sys.argv[1:]:
    said = json.load(open(path))
    assert set(said) == set(key), path
    flag = {f: v["verdict"] == "BUG" for f, v in said.items()}
    bugs = [f for f in key if key[f][1] == "BUG"]
    sound = [f for f in key if key[f][1] == "SOUND"]
    print(f"{path.rsplit('/', 1)[-1]}: caught {sum(flag[f] for f in bugs)}/{len(bugs)}, "
          f"false alarms {sum(flag[f] for f in sound)}/{len(sound)}")
    print("   missed:", [key[f][0] for f in bugs if not flag[f]],
          "| also missed by probes:", [key[f][0] for f in bugs if not flag[f] and not probe[f][0]])
    print("   false alarms:", [(key[f][0], said[f]["reason"]) for f in sound if flag[f]])
    for f in bugs[:4] + [f for f in bugs if key[f][0] in ("variance_scaling", "missing_relu")]:
        print(f"   {key[f][0]:22s} {said[f]['confidence']}  {said[f]['reason']}")
