"""Reproduce the two separately decided research panels."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import analyze
import audit
import chart
import retention_audit
import tables


def check_index(root):
    with (root/"runs.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    audit.require(len(rows) == len({r["job_id"] for r in rows}) == len({r["name"] for r in rows}) == 9,
                  "incomplete index")
    for r in rows:
        sequential = r["name"].endswith("-sequential")
        folder, n, run = ("sequential", 63, "52656791643") if sequential else ("receipts", 260, "52653024385")
        path = root/folder/(r["name"]+".jsonl")
        audit.require(hashlib.sha256(path.read_bytes()).hexdigest() == r["sha256"]
                      and r["run"] == run and r["exit"] == "0" and r["conclusion"] == "success"
                      and 0 < float(r["rss_mib"]) <= 3584 and 0 < float(r["seconds"]) <= 3900
                      and int(r["records"]) == n, "invalid index entry")
        with path.open(encoding="utf-8") as f:
            start = audit.decode(next(f))
            audit.require(start["source"]["source_checkout_sha"] == r["commit"]
                          and f"{start['seed']}-{start['mode']}" == r["name"], "indexed revision")


def rebuild(root, output):
    check_index(root)
    jobs = audit.matrix(root/"receipts")
    data = analyze.archive(jobs)
    follow, sequential = retention_audit.collect(root/"sequential")
    output.mkdir(parents=True, exist_ok=True)
    for name, result in (("summary", data), ("sequential_summary", follow)):
        (output/(name+".json")).write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+"\n",
                                           encoding="utf-8")
    analyze.write_csv(jobs, output)
    analyze.write_csv(sequential, output, "sequential_responses.csv")
    (output/"MEASUREMENTS.md").write_text(tables.render(data), encoding="utf-8")
    (output/"orders.svg").write_text(chart.render(jobs), encoding="utf-8")
    (output/"SEQUENTIAL.md").write_text(retention_audit.render(follow), encoding="utf-8")
    return data["primary"], follow["passed"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    print(rebuild(Path(__file__).resolve().parent, args.out))
