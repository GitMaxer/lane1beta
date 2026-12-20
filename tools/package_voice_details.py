"""Bundle the compact profiles, frozen observations and source for an independent audit."""
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile


def resources(d):
    data={}
    for path in sorted(d.glob("*.log")):
        lines=path.read_text(encoding="utf-8").splitlines()
        m=re.search(r"завершился с кодом (\d+) за ([\d.]+) мин.*?пик памяти ([\d.]+) ГБ при лимите ([\d.]+) ГБ", "\n".join(lines))
        data[path.name]=dict(guard=next((l for l in lines if "RAM cap" in l),None),
                             complete=bool(m),exit=int(m[1]) if m else None,
                             minutes=float(m[2]) if m else None,peak_GB=float(m[3]) if m else None,
                             cap_GB=float(m[4]) if m else None)
    return data


def inputs(d):
    for p in d.iterdir():
        if p.is_file() and p.suffix in {".log",".pt",".md",".txt",".json"}:
            yield p
    for p in Path("ziwago").rglob("*.py"):
        yield p
    for path in ("ziwago/cognition/language/assets","ziwago/v1_spec/assets","ziwago/v2_spec/assets"):
        yield from (p for p in Path(path).iterdir() if p.suffix in {".json",".csv",".sha256",".yaml"})
    yield Path("data/gpt2/vocab.json")
    yield Path("data/gpt2/merges.txt")
    for p in Path("tools").glob("*voice*.py"):
        yield p
    for p in ("tools/limited_run.py","tools/rescore_population_credit.py",
              "tools/rescore_detail_state.py","tools/rescore_detail_extension.py",
              "tools/voice_train.json","tools/voice_eval.json","tests/test_voice_detail_transition.py","docs/DIGITAL_ORGANISM.md",
              "MODULE_MAP_TABLE_2026-11-13.md","AGENTS.md"):
        yield Path(p)
    for p in (d/"all_tests.txt").read_text().split():
        yield Path(p)
    for n in (42,43):
        old=d.parent/"voice_event_focus"
        for k in ("axis","consolidated"):
            yield old/f"{k}{n}.pt"
        for k in ("focus","independent","names","longer"):
            yield old/f"{k}_axis{n}.log"
            yield old/f"trajectory_{k}_axis{n}.pt"
        old=d.parent/"voice_active_experience"
        yield old/f"explore{n}.log"
        for k in ("seed","batch_c","next_batch_b","links","study_1" if n==42 else "study_3"):
            yield old/f"events_{k}{n}.pt"
        for k,stem in (("voice_selective_memory","growth"),("voice_partner_trace","native")):
            yield d.parent/k/f"grow{n}.log"
            yield d.parent/k/f"events_{stem}{n}.pt"
        yield d.parent/"voice_partner_trace"/f"teach{n}.log"
        yield d.parent/"voice_partner_trace"/f"events_native_send{n}.pt"


if __name__=="__main__":
    d=Path(sys.argv[1]).resolve().relative_to(Path.cwd())
    manifest=resources(d)
    members=sorted(set(inputs(d)))
    # The project data directory can be a junction to a separate data disk.
    bpe={"data/gpt2/vocab.json":"196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
         "data/gpt2/merges.txt":"1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"}
    for p in members:
        if p.as_posix() in bpe and hashlib.sha256(p.read_bytes()).hexdigest()==bpe[p.as_posix()]:
            continue
        if not p.is_file() or not p.resolve().is_relative_to(Path.cwd()):
            raise ValueError(p)
    data=json.dumps(manifest,ensure_ascii=False,indent=2).encode()
    log=d/"resources.json"
    if not log.exists():
        log.write_bytes(data)
        members.append(log)
    if log.read_bytes()!=data:
        raise ValueError("Resource manifest out of date")
    target=d.parent/"ZIWAGO_VOICE_DETAILS_evidence.zip"
    digests={p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in members}
    with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in members:
            z.write(p,p.as_posix())
        z.writestr("SHA256.json",json.dumps(digests,indent=2))
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None and len(z.namelist())==len(digests)+1
        assert all(hashlib.sha256(z.read(p)).hexdigest()==h for p,h in json.loads(z.read("SHA256.json")).items())
    print(target,len(members),target.stat().st_size,hashlib.sha256(target.read_bytes()).hexdigest())
