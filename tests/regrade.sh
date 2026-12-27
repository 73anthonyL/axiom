#!/usr/bin/env bash
# Recompute every published grade from the saved verdicts, four at a time, and compare.
set -uo pipefail
out=$(mktemp -d)
export OMP_NUM_THREADS=1

F=(results/cases/{day1,dev2,dev3,blind_dev,blind_round2,data_faults,roundA,roundA_first}.jsonl)
H=(results/cases/*.jsonl results/roundF/cases.jsonl)
N=("${H[@]}" results/roundH/cases.jsonl)

regrade() {  # folder under results, then the cases its rivals were trained on
    local name=$1 new="$out/${1//\//_}.json"
    shift
    uv run --no-sync python -m axiom.grade "results/$name/judged.jsonl" --out "$new" --train "$@" \
        > /dev/null && uv run --no-sync python tests/same_grade.py "$new" "results/$name/grade.json"
}

compare() {  # script, two folders under results, published result: the registered comparisons
    local new; new=$(mktemp "$out/compareXXXXXX")
    uv run --no-sync python "bugs/human/$1.py" "results/$2/judged.jsonl" "results/$3/judged.jsonl" \
        "$new" > /dev/null && uv run --no-sync python -c '
import json, sys
new, old = (json.load(open(p), parse_float=lambda x: round(float(x), 9)) for p in sys.argv[1:])
assert new == old, (new, old)
print(new["result"], new["four"]["difference"], new["four"]["ci95"])
' "$new" "results/$2/$4.json"
}

same=0
check() {  # run every line of the list at once, then show what each one said
    local i=0 line
    while read -r line; do
        (eval "$line" > "$out/$i.log" 2>&1 && touch "$out/$i.ok") &
        i=$((i + 1))
    done <<< "$1"
    wait
    i=0
    while read -r line; do
        if [ -e "$out/$i.ok" ]; then same=$((same + 1)); else echo "DIFFERENT:"; fi
        echo "${line%% \"*}: $(cat "$out/$i.log")"
        rm -f "$out/$i.ok"
        i=$((i + 1))
    done <<< "$1"
}

check 'regrade roundF "${F[@]}"
regrade roundH "${H[@]}"
regrade roundN "${N[@]}"
regrade shortN "${N[@]}"'
check 'regrade small/haiku "${N[@]}"
regrade small/sonnet "${N[@]}"
regrade builtin "${N[@]}"
compare small_readers small/haiku shortN against_opus
compare small_readers small/sonnet shortN against_opus
compare two_readers builtin shortN against_agents'
echo "$same of 10 the same"
[ "$same" = 10 ]
