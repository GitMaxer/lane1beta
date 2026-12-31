"""M387–M388: bounded synthetic engineering test, no native or corpus claim."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .corpus_context_bank import Packet,PackedPacket,ContextBank,contribution
from .corpus_ppmi_primitives import prior
from .observed_projection_basis import ObservedProjectionBasis,ProjectionQualifiedContext
from .projection_basis_archive import seal as seal_v1,restore as restore_v1
from .projection_basis_archive_v2 import seal,restore,fit_content_pins,upgrade_v1
from .independent_projection_charts import IndependentProjectionCharts
from .projection_repair_lineage import begin,repair,export_lineage,restore_lineage

def run(seed):
    rng=np.random.default_rng(seed);n=512;w=128;keys=rng.normal(size=(n,64))
    ref=[Packet.observe('reference',[rng.integers(0,n,4096)])];p=prior(contribution(ref[0],n,3),.75)
    def packets(prefix,num):return [PackedPacket.observe(f'{prefix}{i}',[rng.integers(0,n,800)])for i in range(num)]
    f=packets('fit',36);s=packets('support',12);peer=packets('peer',36)
    def fit(ds,offset=0):return ObservedProjectionBasis(p,ds,width=w,seed=seed+offset,shift=0.)
    a=fit(f);b=fit(peer,1);ap=a.pin();expected={x.source:x.pin for x in f};cp=fit_content_pins(f,expected_fit_pins=expected);kw=dict(expected_owner=ap,expected_prior=a._prior_pin,expected_fit_pins=expected)
    v1,h1=seal_v1(a,expected_owner=ap);t=time.perf_counter();v2,h2=seal(a,expected_owner=ap);seal_sec=time.perf_counter()-t
    t=time.perf_counter();cold=restore(v2,expected_archive=h2,expected_fit_content=cp,**kw);restore_sec=time.perf_counter()-t
    assert upgrade_v1(v1,expected_archive=h1,original_fit_packets=f,**kw)==(v2,h2)
    assert seal_v1(cold,expected_owner=ap)==(v1,h1)
    def bank(owner):return ContextBank(keys,owner.matrix(expected_pin=owner.pin()),ref,s,shift=0.)
    a_bank=bank(a);cold_bank=bank(cold);b_bank=bank(b)
    la=ProjectionQualifiedContext(a,a_bank,expected_basis=ap,expected_bank=a_bank.pin());lc=ProjectionQualifiedContext(cold,cold_bank,expected_basis=ap,expected_bank=cold_bank.pin())
    exact=qualified=0
    for cue in keys:
        x=la.read(cue,expected_basis=ap,expected_bank=a_bank.pin());y=lc.read(cue,expected_basis=ap,expected_bank=cold_bank.pin());assert (x is None)==(y is None)
        if x is not None:assert x[0]==y[0] and np.array_equal(x[1],y[1]);qualified+=1
        exact+=1
    alias=Packet.observe('renamed-fit',[np.frombuffer(row,dtype='<i4')for row in f[0].rows]);alias_bank=ContextBank(keys,cold.matrix(expected_pin=ap),ref,[alias,*s[1:]],shift=0.)
    legacy=restore_v1(v1,expected_archive=h1,**kw)
    # This documents the former name-only boundary, not a bypass of a
    # production source gate. The v2 restore closes it under the same pins.
    ProjectionQualifiedContext(legacy,alias_bank,expected_basis=ap,expected_bank=alias_bank.pin())
    try:ProjectionQualifiedContext(cold,alias_bank,expected_basis=ap,expected_bank=alias_bank.pin())
    except ValueError:alias_refused=1
    else:raise AssertionError('cold renamed FIT allowed')
    chart=IndependentProjectionCharts([('a',cold,cold_bank),('b',b,b_bank)]);line=begin(chart,expected_charts=chart.pin());old_peer=[chart.read(k,expected_pin=chart.pin()).components[1]for k in keys]
    cold.withdraw(f[0].source,expected_pin=ap,expected_source=f[0].pin);a1=fit(f[1:])
    t=time.perf_counter();first,l1=repair(chart,'a',a1,bank(a1),expected_current=chart.pin(),lineage=line,expected_lineage=line.pin,expected_retained={x.source:x.pin for x in f[1:]},expected_new={});repair1_sec=time.perf_counter()-t
    lineage_bytes=export_lineage(l1,expected_lineage=l1.pin);l1=restore_lineage(lineage_bytes,expected_lineage=l1.pin,expected_charts=first.pin())
    a1.withdraw(f[1].source,expected_pin=a1.pin(),expected_source=f[1].pin);bad=fit([*f[2:],alias]);bad_bank=bank(bad);retained={x.source:x.pin for x in f[2:]}
    try:repair(first,'a',bad,bad_bank,expected_current=first.pin(),lineage=l1,expected_lineage=l1.pin,expected_retained=retained,expected_new={alias.source:alias.pin})
    except ValueError:older_alias_refused=1
    else:raise AssertionError('historically retired content allowed')
    a2=fit(f[2:]);t=time.perf_counter();final,l2=repair(first,'a',a2,bank(a2),expected_current=first.pin(),lineage=l1,expected_lineage=l1.pin,expected_retained=retained,expected_new={});repair2_sec=time.perf_counter()-t
    peer_exact=0
    for i,k in enumerate(keys):
        out=final.read(k,expected_pin=final.pin()).components[1];old=old_peer[i];assert out.receipt==old.receipt and (out.field is None)==(old.field is None)
        if old.field is not None:assert np.array_equal(out.field,old.field)
        peer_exact+=1
    assert len(l2.retired_content)==2 and l2.generation==2
    return dict(seed=seed,rows=n,width=w,fit_sources=len(f),legacy_bytes=len(v1),content_envelope_bytes=len(v2),overhead_bytes=len(v2)-len(v1),seal_seconds=seal_sec,restore_seconds=restore_sec,read_exact=exact,qualified=qualified,legacy_alias_witness=True,cold_alias_refused=alias_refused,older_alias_refused=older_alias_refused,peer_exact=peer_exact,repair_seconds=[repair1_sec,repair2_sec],retired_history=2,lineage_bytes=len(lineage_bytes))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();panels=[]
    for seed in (387101,387111,387121):
        result=run(seed);panels.append(result);print(result,flush=True)
    a.out.write_text(json.dumps(dict(complete=True,scope='synthetic bounded FIT content-envelope engineering regression, no actual corpus/native qualification',panels=panels),indent=2,sort_keys=True)+'\n')
