"""Independently compare selected token IDs, EOS and physical coverage."""
import argparse
from collections import Counter
import json
from pathlib import Path


def load(log):
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()
            if line.startswith("{")]


def score(log):
    records = load(log)
    rows = [r for r in records if r["stage"]=="free" and r.get("gold")]
    expected, = [r for r in records if r["stage"]=="score"]
    model, = [r for r in records if r["stage"]=="loaded"]
    report = []
    for r in rows:
        gold, chosen = r["gold"],r["ids"]
        if not (len(r["spikes"]) == len(r["winners"]) == len(r["ticks"])):
            raise ValueError(f"{log}: missing physical support")
        if len(chosen)>len(r["ticks"]):
            raise ValueError(f"{log}: emitted a token without a dwell")
        if any(s<=0 or w<=0 for s,w in zip(r["spikes"][:len(chosen)],r["winners"][:len(chosen)])):
            raise ValueError(f"{log}: choice without a physical zonal winner")
        if any(not t or t>4*(1+model["cfg"]["recovery"]) for t in r["ticks"]):
            raise ValueError(f"{log}: invalid dwell budget")
        common = next((i for i,(a,b) in enumerate(zip(gold,chosen)) if a!=b),min(len(gold),len(chosen)))
        exact = chosen==gold and r["finish"]=="learned_eos"
        if exact != r["exact"] or (exact and r["answer"]!=r["expected"]):
            raise ValueError(f"{log}: scoring mismatch")
        report.append(dict(prompt=r["prompt"],generated=r["answer"],stop=r["finish"],
                        exact=exact,common_prefix=common,expected_length=len(gold),
                        first=common>0,ticks=sum(r["ticks"]), decisions=len(chosen),
                        wrong_token=common<len(chosen), expected_next=gold[common:common+1],
                        actual_next=chosen[common:common+1],continuous=r["continuous"]))
    counts = dict(scored=len(rows),first=sum(r["first"] for r in report),
                  exact_with_eos=sum(r["exact"] for r in report),
                  learned_eos=sum(r["stop"]=="learned_eos" for r in report))
    if any(expected[k]!=v for k,v in counts.items()):
        raise ValueError(f"{log}: in-run summary mismatch")
    return dict(model=model, **counts, stops=dict(Counter(r["stop"] for r in report)),
                ticks=sum(r["ticks"] for r in report), emitted=sum(r["decisions"] for r in report),
                correct_prefix=sum(r["common_prefix"] for r in report),
                wrong_token_turns=sum(r["wrong_token"] for r in report),
                expected_length=sum(r["expected_length"] for r in report),rows=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs",type=Path,nargs="+")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    details = {p.stem:score(p) for p in args.logs}
    if len(details)!=len(args.logs):
        raise ValueError("Duplicate run names")
    for run,d in details.items():
        print(run,d["first"],d["exact_with_eos"],d["stops"],d["wrong_token_turns"],
              d["correct_prefix"],d["emitted"],d["expected_length"],d["ticks"])
    args.out.write_text(json.dumps(details,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")


if __name__ == "__main__":
    main()
