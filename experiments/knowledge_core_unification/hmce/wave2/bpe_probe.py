"""Actual public BPE, source/asset pins checked by UKC's existing BPE class."""
import importlib.util
import sys
import json
from pathlib import Path
from hashlib import sha256
from scope_benchmark import build,panel
from scope_bpe import bind_scope
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
def run():
    p=HERE.parents[1]/"input_compiler"/"compiler.py"
    if sha256(p.read_bytes()).hexdigest()!="2dc43c0c702dcf72232a6f1b808268be73f9bbf493ebd72444ee5942f172fdc5":
        raise RuntimeError("source compiler pin")
    spec=importlib.util.spec_from_file_location("hmce2_pinned_input",p)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    b=m.BPE(ROOT/"ziwago/app/tokenizer.py",ROOT/"data/gpt2/vocab.json",ROOT/"data/gpt2/merges.txt")
    a=build();good,bad=panel();rows=[];altered=0
    for raw,expected in good+[(x,()) for x in bad]:
        raw=raw.encode();ids=b.encode(raw);r=bind_scope(a,raw,b,ids);rows.append(dict(raw=raw.decode(),**r))
        try:bind_scope(a,raw,b,ids[:-1])
        except ValueError:altered+=1
        else:raise RuntimeError("altered IDs accepted")
    return dict(cases=len(rows),spans=sum(len(r["spans"]) for r in rows),altered_refused=altered,rows=rows)
if __name__=="__main__":print(json.dumps(run(),ensure_ascii=False,indent=2,sort_keys=True))
