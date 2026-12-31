"""M384 actual independently trained chart repair after withdrawn FIT article.
Compare selective rebuild against fresh full two-chart reconstruction on the
same retained FIT/support sources and seeds; unchanged chart is exact.
"""
import argparse,json,random,time
from pathlib import Path
import numpy as np
import torch
from .flat_lexical_path_fixture import source_data,input_weights
from .benchmark_corpus_hdc_geometry import source,evaluate
from .benchmark_observed_projection_stock_cue import packets_for
from .corpus_ppmi_primitives import prior
from .corpus_context_bank import ContextBank,contribution
from .observed_projection_basis import ObservedProjectionBasis
from .independent_projection_charts import IndependentProjectionCharts
from .packed_context_projection import PackedBipolarProjection
from .projection_chart_repair import prepare_repair
from hashlib import sha256
def run(core,seed,data,docs,sl,assets):
    vocab,ref,*_=data;ix={w:i for i,w in enumerate(vocab)};fixed=input_weights(core);clock=int(core.chemistry.tick)
    from ziwago.organism.trainer_handoff import data_sha256
    snap=core.export_runtime_state();root=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def key(w):return core.compute_stimulus_vec64(core.encode_text(w)).detach().float().cpu().contiguous().numpy().reshape(-1).copy()
    try:keys=np.asarray([key(w)for w in vocab],dtype=np.float64)
    finally:core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==root
    parts,tokens=packets_for(assets,docs,vocab,seed);r=contribution(ref[0],len(vocab),3)
    for x in ref[1:]:r+=contribution(x,len(vocab),3)
    pr=prior(r,.75);halves=[[],[]]
    for packet in parts[0]:halves[int(sha256(packet.source.encode()).hexdigest()[:8],16)%2].append(packet)
    rows=[(ix[r['word1']],ix[r['word2']],float(r['SimLex999']),r['POS'],float(r['Assoc(USF)']))for r in sl if r['word1']in ix and r['word2']in ix];common=sorted(set(x for r in rows for x in r[:2]))
    def build(f,s):
        basis=ObservedProjectionBasis(pr,f,width=128,seed=s);packed=PackedBipolarProjection.observe(basis.matrix(expected_pin=basis.pin()));bank=ContextBank(keys,packed,ref,parts[1],radius=3,exponent=.75,shift=1.,min_sources=2,min_cos=.9999,min_margin=1e-5);return basis,bank
    ba,ma=build(halves[0],seed+1);bb,mb=build(halves[1],seed+2);charts=IndependentProjectionCharts([('a',ba,ma),('b',bb,mb)]);old=charts.pin();before={};pred0=np.zeros((len(vocab),256))
    for i in common:
        z=charts.read(keys[i],expected_pin=old)
        if z.full is not None:before[i]=z;pred0[i]=z.full
    src=halves[0][0];ba.withdraw(src.source,expected_pin=ba.pin(),expected_source=src.pin);blocked=charts.pin()
    retained=halves[0][1:];pins={x.source:x.pin for x in retained}
    t=time.perf_counter();new_a,new_m=build(retained,seed+1);out=prepare_repair(charts,'a',new_a,new_m,expected_current=blocked,expected_retained=pins,expected_new={});local=time.perf_counter()-t
    t=time.perf_counter();other_a,other_m=build(retained,seed+1);other_b,other_bm=build(halves[1],seed+2);control=IndependentProjectionCharts([('a',other_a,other_m),('b',other_b,other_bm)]);full=time.perf_counter()-t
    assert out.pin()==control.pin() and charts.pin()==blocked and mb.pin()==other_bm.pin() and np.array_equal(mb._fields,other_bm._fields) and np.array_equal(new_m._fields,other_m._fields)
    pred1=np.zeros_like(pred0);count=0;changed=0;negative=0
    for i,z in before.items():
        a=out.read(keys[i],expected_pin=out.pin());b=control.read(keys[i],expected_pin=control.pin());p=charts.read(keys[i],expected_pin=blocked)
        assert p.full is None and a.full is not None and np.array_equal(a.full,b.full) and tuple(x.receipt for x in a.components)==tuple(x.receipt for x in b.components) and np.array_equal(a.components[1].field,z.components[1].field)and a.components[1].receipt==z.components[1].receipt
        assert out.read(keys[i],expected_pin=old)is None and out.read(keys[i],expected_pin=blocked)is None
        pred1[i]=a.full;changed+=not np.array_equal(a.components[0].field,z.components[0].field);count+=1;negative+=2
    for kw in (dict(expected_current=old,expected_retained=pins,expected_new={}),dict(expected_current=blocked,expected_retained=pins,expected_new={src.source:src.pin})):
        try:prepare_repair(charts,'a',new_a,new_m,**kw)
        except ValueError:negative+=1
        else:raise AssertionError('unsafe repair accepted')
    assert input_weights(core)==fixed and int(core.chemistry.tick)==clock
    return dict(seed=seed,tokens=tokens,retained_fit=len(retained),unchanged_fit=len(halves[1]),local_seconds=local,full_seconds=full,qualified_exact=count,affected_fields_changed=changed,unrelated_fields_exact=count,rejections=negative,quality_before=evaluate(pred0,rows),quality_after=evaluate(pred1,rows),full_all_rows_exact=len(vocab)*2)
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);data=source_data(a.assets);docs,_,_,_,_,sl=source(a.assets);panels=[]
    for seed in (384101,384111,384121):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:x=run(core,seed,data,docs,sl,a.assets);panels.append(x);print(x,flush=True)
        finally:core.close()
        a.out.write_text(json.dumps(dict(complete=len(panels)==3,scope='actual source-disjoint local FIT re-training, exact full two-chart baseline, old blocked generation stays readable only partially, no production pointer swap',panels=panels),indent=2,sort_keys=True)+'\n')
