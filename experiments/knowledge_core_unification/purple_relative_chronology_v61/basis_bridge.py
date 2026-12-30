"""Cross-check P61 occurrence evidence against exact Wave11 typed credit basis.
No typed basis used to steer inference or write native W.
"""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np,torch
import typed_geometry as tg
import typed_credit_basis as tb
from audit import archive,require

PINS={tg:'ca2a99f66847c1429af6506b7c6c28c50e24b8e0f727b00e4cf5134997548e3c',tb:'6f9d2b6fa645192a23993aa0e3417b22405f4713284fd9ee22aea5377ef92bb2'}
def run(path):
    require(all(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==v for m,v in PINS.items()),'exact Wave11 typed basis code')
    a,seen,sources,pairs=archive(path);basis=tb.TypedCreditBasis(seed=6101);test=[]
    def witness(src,cell):
        k=src['source_id'];p,f,d=seen[cell,k]
        require(f['event']and f['read']is not None,'actual committed read')
        spans=tuple(tg.Span(e['span']['start'],e['span']['end'])for e in src['events'])
        query=(tg.Span(src['query']['span']['start'],src['query']['span']['end']),)
        factors=(tb.LiteralFactor('literal_order',spans,'ordered'),tb.LiteralFactor('event_group',spans,'unordered'),tb.LiteralFactor('query_marker',query,'ordered'))
        raw=src['raw'].encode();require(all(s.text(raw)==e['span']['literal']for s,e in zip(spans,src['events'])),'exact raw ordered events')
        split=src['split']if src['split']in ('fit','cal')else'heldout'
        return tb.NativeReadWitness.from_array(k,0,raw,0,split,factors,'event_group',np.asarray(f['read']),True,'archived_native','Blue G13h actual fixed AB_A')
    duplicate_refusal=False
    for x,y in pairs:
        for src in (x,y):
            w=witness(src,'AB_A')
            if w.split=='heldout':test.append(w);continue
            basis.observe(w)
            if not duplicate_refusal:
                try:basis.observe(witness(src,'BA_A'))
                except (RuntimeError,ValueError):duplicate_refusal=True
                require(duplicate_refusal,'same literal source and position must not become second independent witness')
    result=basis.fit();held=[]
    for w in test:
        r=basis.propose(w,'literal_order','stock')
        held.append(dict(source=w.source_id,status=r.status,original_read_sha=r.original_read_sha,new_read_sha=r.new_read_sha))
    require(not result['factors']['literal_order']['qualified'],'identical fixed physical package does not qualify literal chronology basis')
    return dict(exact_Wave11_pins={m.__name__:v for m,v in PINS.items()},archive_sha=a['archive_raw_sha'],basis_fit=result,held_stock=held,same_source_duplicate_physical_arm_refused=duplicate_refusal,scope='actual source literal factors on fixed physical AB_A; physical-order contrast of same raw source is not independent typed factor evidence; no learned read/write')
def main():
 p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();torch.set_num_threads(1);a.out.write_text(json.dumps(run(a.archive),sort_keys=True,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
