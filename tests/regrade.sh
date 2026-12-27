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

against_opus() {  # the registered comparison of docs/prereg/small_readers.md
    uv run --no-sync python bugs/human/small_readers.py "results/small/$1/judged.jsonl" \
        results/shortN/judged.jsonl "$out/$1.json" > /dev/null &&
        uv run --no-sync python -c '
import json, sys
new, old = (json.load(open(p), parse_float=lambda x: round(float(x), 9)) for p in sys.argv[1:])
assert new == old, (new, old)
print(new["result"], new["four"]["difference"], new["four"]["ci95"])
' "$out/$1.json" "results/small/$1/against_opus.json"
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
against_opus haiku
against_opus sonnet'
echo "$same of 8 the same"
[ "$same" = 8 ]
