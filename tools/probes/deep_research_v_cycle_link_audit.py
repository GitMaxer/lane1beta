#!/usr/bin/env python3
"""Read-only research evidence/link audit and reusable external source index."""
import argparse,collections,json,re,subprocess
from pathlib import Path
from urllib.parse import urlparse
ROOT=Path(__file__).resolve().parents[2]
REPORTS=ROOT/"reports/research"
LINK=re.compile(r"\]\(([^)]+)\)")
def git(*args):return subprocess.check_output(["git","-C",str(ROOT),*args],text=True).strip()
def run(a):
    coverage={};sources=collections.defaultdict(set)
    for p in sorted(REPORTS.glob("*_v*/README.md")):
        m=re.search(r"_v(\d+)$",p.parent.name)
        if not m:continue
        n=int(m.group(1))
        if not a.start<=n<=a.end:continue
        if n in coverage:raise ValueError(f"duplicate phase directory {n}")
        coverage[n]=str(p.relative_to(ROOT))
        for link in LINK.findall(p.read_text()):
            if link.startswith(("http://","https://")):sources[link.rstrip("/")].add(f"V{n}")
    # V405 was the integration-matrix review, explicitly a document-only
    # phase. V540 was blocked and must not be counted completed.
    analysis={405:"reports/research/AUTONOMOUS_CYCLE_INTEGRATION_MATRIX.md"} if a.start<=405<=a.end else {}
    blocked={540:"reports/research/main_source_revision_anchor_v540/README.md"} if a.start<=540<=a.end else {}
    for n,p in analysis.items():
        if not (ROOT/p).is_file() or n in coverage:raise ValueError("analytic phase evidence")
    for n,p in blocked.items():
        if coverage.get(n)!=p:raise ValueError("blocked phase evidence")
    missing=[i for i in range(a.start,a.end+1) if i not in coverage and i not in analysis]
    docs=["AUTONOMOUS_CYCLE_2026-12-28.md","AUTONOMOUS_CYCLE_RESULT_RU.md","AUTONOMOUS_CYCLE_INTEGRATION_MATRIX.md","DURABLE_OWNER_ARCHIVE_PROTOCOL.md","AUTONOMOUS_CYCLE_INTEGRATION_CHECKLIST.md"]
    local={}
    for d in docs:
        p=REPORTS/d;links=LINK.findall(p.read_text());bad=[];n=0
        for link in links:
            if link.startswith(("https://","http://")):
                sources[link.rstrip("/")].add(d);continue
            if link.startswith("#"):continue
            n+=1
            if not (p.parent/link.split("#")[0]).exists():bad.append(link)
        local[d]=dict(links=n,missing=bad)
    if missing or any(x["missing"] for x in local.values()):raise ValueError(f"unresolved evidence: {missing}, {local}")
    files=git("diff","--name-only",a.initial+"..HEAD").splitlines();core=[p for p in files if p.startswith("ziwago/") and not p.startswith("ziwago/research/")]
    possible_credential=[p for p in files if re.search(r"(^|/)(\.env|git\.env|credentials|token\.txt)(/|$)",p,re.I)]
    if core or possible_credential:raise ValueError("unexpected core or credential path in cycle diff")
    rows=[dict(url=u,domain=urlparse(u).netloc,linked_from=sorted(v)) for u,v in sorted(sources.items())]
    stats=dict(audited_head=git("rev-parse","HEAD"),initial_revision=git("rev-parse",a.initial),phase_range=[a.start,a.end],phase_directory_count=len(coverage),analytic_phase_count=len(analysis),blocked=blocked,completed_phase_records=len(coverage)+len(analysis)-len(blocked),local_link_audit=local,distinct_linked_external_urls=len(rows),external_domains=dict(collections.Counter(x["domain"] for x in rows)),changed_paths=len(files),commit_count=int(git("rev-list","--count",a.initial+"..HEAD")),research_modules=sum(x.startswith("ziwago/research/") for x in files),research_probe_files=sum(x.startswith("tools/probes/") for x in files),research_test_files=sum(x.startswith("tests/test_research_") for x in files),report_files=sum(x.startswith("reports/research/") for x in files),other_paths=[x for x in files if not x.startswith(("ziwago/research/","tools/probes/","tests/test_research_","reports/research/"))],native_core_changed_paths=core,credential_named_paths=possible_credential,release_permitted=False)
    return stats,rows
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--initial",default="2ee61ccc2afc24637a63376d80ec575642367882");q.add_argument("--start",type=int,default=21);q.add_argument("--end",type=int,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    stats,rows=run(a);a.output_dir.mkdir(parents=True,exist_ok=True)
    (a.output_dir/"summary.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")
    (a.output_dir/"source_index.json").write_text(json.dumps(dict(note="Deduplicated linked URL inventory, not number of distinct read papers; aliases, public assets and repositories can coexist.",references=rows),indent=2)+"\n")
    print(stats)
if __name__=="__main__":main()
