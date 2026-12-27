"""Small CPU alternating timing; no T4 or end-to-end speed claim."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import statistics
import tempfile
import time

import torch

from ziwago.core import sdr
from ziwago.organism import flat
from test_night06_vsa_identity import real_flat
from ziwago.organism.trainer_handoff import data_sha256


def prior_module(path):
    spec=importlib.util.spec_from_file_location("ziwago.core._nightlab_prior_sdr",path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def prior_vec(path):
    tree=ast.parse(Path(path).read_text(),filename=str(path))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="ZiwagoPureSynapticDialogueOrganismV14")
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="get_vec64")
    scope=dict(vars(flat))
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),"exec"),scope)
    return scope["get_vec64"]


def measure(a,b,count):
    assert torch.equal(a(),b())
    for _ in range(10):a();b()
    samples=[]
    for i in range(10):
        row={}
        for name,fn in ([("prior",a),("candidate",b)] if i%2==0 else [("candidate",b),("prior",a)]):
            start=time.perf_counter()
            for _ in range(count):fn()
            row[name]=(time.perf_counter()-start)*1e6/count
        samples.append(row)
    return dict(prior_us=statistics.median(s["prior"] for s in samples),
                candidate_us=statistics.median(s["candidate"] for s in samples),
                paired_ratio=statistics.median(s["candidate"]/s["prior"] for s in samples))


def run(a,old_vec):
    torch.set_num_threads(2)
    rows=[]
    for n in (1,64,256):
        x=torch.arange(n,dtype=torch.long)
        old=a.HashedCorticalSDREncoder(seed=21);new=sdr.HashedCorticalSDREncoder(seed=21)
        rows.append(dict(owner="hashed",batch=n,**measure(lambda:old.encode_tokens(x),lambda:new.encode_tokens(x),100)))
    with tempfile.TemporaryDirectory() as d:
        path=Path(d);c=real_flat(path)
        v=c.get_vec64(3);assert torch.equal(v,old_vec(c,3))
        anchor=data_sha256(c.export_runtime_state())
        rows.append(dict(owner="warm Flat.get_vec64",**measure(lambda:old_vec(c,3),lambda:c.get_vec64(3),20000)))
        assert data_sha256(c.export_runtime_state())==anchor
        args=(str(path/"vocab.json"),str(path/"merges.txt"))
        old=a.CompositionalVSABPEEncoder(*args,n_base=3,seed=19)
        new=c.vsa_encoder
        for tid in (0,3,5,7):
            rows.append(dict(owner="actual BPE projection",tid=tid,
              **measure(lambda:old.project_token_to_cortex(tid),lambda:new.project_token_to_cortex(tid),100)))
    return rows

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--prior-sdr",required=True);p.add_argument("--prior-flat",required=True)
    arg=p.parse_args()
    print(json.dumps(run(prior_module(arg.prior_sdr),prior_vec(arg.prior_flat)),sort_keys=True,separators=(",",":")))
