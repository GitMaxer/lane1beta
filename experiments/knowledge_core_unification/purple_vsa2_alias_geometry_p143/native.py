"""Actual BPE conditional action/domain geometry, retain raw proof."""
import argparse,json,random
from collections import Counter
from pathlib import Path
from hashlib import sha256
import numpy as np
from .geometry import project,carrier
from ..purple_vsa2_alias_common_hkb_p140.fixture import fixture
from ..purple_vsa2_domain_alias_p139.native import ALIASES
from ..purple_vsa2_domain_alias_p139.alias import Aware
from ..purple_vsa2_context_sense_p124.sense import Compiled
from ..purple_vsa2_context_sense_p124.native import DOMAINS
from ..purple_vsa2_compositional_source_p113.native import capture,SCOPES,HELD_PAIRS
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10547,10549)

def trial(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    G,L,D,S,M,J,A=fixture(core);base=Compiled(M,512,seed);aware=Aware(base,A)
    class ExactFactor:
        def __init__(self,m):self.memory=m;self.pin="flat-"+m.digest
        def read(self,lex,d):
            status,label=self.memory.support(lex,d)
            return ("candidate_only",label) if status=="qualified" else (status,None)
    flat=Aware(ExactFactor(M),A)
    counts=Counter();raw_cos=[];canonical_cos=[];anchors={}
    def apply(c,ctx,model=aware,foreign=False):
        _,v,s,h=c;rec=ContextReceipt.from_observation(ctx,h,v,s)
        return project(G,L,D,S,J,model,v,s,rec,expected_source=("0"*64 if foreign else h),
                    expected_pins=(G.digest,L.digest,D.digest,S.digest,J.digest,model.pin))
    for a,b in HELD_PAIRS:
        for surface,canonical,d,sense,wrong_domain in ALIASES:
            for direction in (0,1):
                agent,patient=(a,b) if direction==0 else (b,a)
                for ctx,suff in SCOPES.items():
                    vset=[]
                    for actor in (0,1):
                        x,y=(agent,patient) if actor==0 else (patient,agent)
                        for lex in (canonical,surface):
                            mid=lex if actor==0 else "was "+lex+" by"
                            for mark in DOMAINS[d]:
                                c=capture(core,x,y,mid,mark+suff)
                                r=apply(c,ctx)
                                assert r==apply(c,ctx,model=flat)
                                counts["flat_parity"]+=1
                                assert r.status=="candidate_only" and r.sense==sense and r.role==actor and r.scope==ctx and not r.fact_authority
                                vset.append(r)
                    c0=vset[0]
                    for r in vset:
                        assert r.canonical==c0.canonical
                        assert r.raw[:2*64*8]==r.canonical[:2*64*8]
                        raw_cos.append(float(carrier(c0.raw)@carrier(r.raw)))
                        canonical_cos.append(float(carrier(c0.canonical)@carrier(r.canonical)))
                        counts["canonical_exact"]+=1
                    assert len({r.source_pin for r in vset})==len(vset)
                    counts["raw_variant_distinct"]+=len({r.raw for r in vset})
                    anchors[(a,b,sense,direction,ctx)]=c0.canonical
                neg=capture(core,agent,patient,surface,DOMAINS[wrong_domain][0]+".")
                assert apply(neg,"plain").status!="candidate_only"
                counts["wrong_domain_refused"]+=1
    for a,b in HELD_PAIRS:
        for _,lex,d,sense,_ in ALIASES:
            for direction in (0,1):
                for ctx in SCOPES:
                    ref=anchors[a,b,sense,direction,ctx]
                    other=next(x[3] for x in ALIASES if x[1]==lex and x[3]!=sense)
                    assert ref!=anchors[a,b,other,direction,ctx]
                    assert ref!=anchors[a,b,sense,1-direction,ctx]
                    assert ref!=anchors[a,b,sense,direction,"imagined" if ctx!="imagined" else "plain"]
                    counts["domain_role_scope_contrast"]+=1
    witness=next(r for r in A.rows if r.group=="alias-0-0")
    dead=Aware(base,A.revoke(witness.group,witness.revision,expected_digest=A.digest))
    a,b=HELD_PAIRS[0]
    assert apply(capture(core,a,b,"phoned"," by phone."),"plain",model=dead).status!="candidate_only"
    assert apply(capture(core,a,b,"called"," by phone."),"plain",model=dead).status=="candidate_only"
    assert apply(capture(core,a,b,"phoned"," by phone."),"plain",foreign=True).status!="candidate_only"
    assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==start
    return dict(seed=seed,physical_ticks=0,counts=dict(counts),raw_carrier_cos_median=float(np.median(raw_cos)),
                raw_carrier_cos_min=float(min(raw_cos)),canonical_carrier_cos_min=float(min(canonical_cos)),
                source_geometry_pin=L.digest,sense_memory=base.pin,gate=True)

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3])
    assert runtime==("87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71",233)
    seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
    try:
        r=trial(core,seed)
        a.out.write_text(json.dumps(dict(scope="P143_actual_alias_conditioned_geometry",runtime=runtime,assets=ASSETS,seeds={str(seed):r}),sort_keys=True,indent=2)+"\n")
    finally:core.close()
if __name__=="__main__":main()
