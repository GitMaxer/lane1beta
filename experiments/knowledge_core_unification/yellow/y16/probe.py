"""Actual native parity of combined detached fact-read accelerators."""
import argparse,contextlib,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import role_native_pilot as orig
import relation_preflight as prep
import relation_writer as rw
import relation_query as rq
import panel as rp
import recovery_bridge as rb
import trace_bank as tb
from replay_basis import MemoBasisReadScope
from independence import EvidenceIndex
from pilot_scope import capture_bank
from ziwago.organism.trainer_handoff import data_sha256
def req(v,m):
    if not v:raise RuntimeError(m)
def run(a,emit):
    req(all(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==h for m,h in(prep.PINS|orig.PINS|rq.PINS|rw.PINS).items()),'exact shared native helpers')
    torch,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    start=time.monotonic()
    def limit():req(time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and orig.ar.available()>=1245184,'bounded fresh owner')
    core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False);writer=None
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
        events=rp.source_panel();facts=rp.observed_facts();rows=prep.freeze(core,events,facts);mapping={r['key']:r for r in rows};initial=nr.digest(core)
        emit(dict(stage='start',seed=a.seed,owner=initial,source=orig.ar.RUNTIME,observer_repair=a.observer_pin,cases=rows,source_declaration=[e.declare()for e in events],execution_permitted=False))
        writer=rw.RelationWriter(core,events,facts);ctrl={m:rq.RelationQuery(core,writer,'context'if m=='context'else'fact',emit)for m in ('context','base','optimized')}
        scheduled=[mapping[e.source_id]for e in rp.native_schedule(events,1)]
        orig.train_wave(core,Flat,scheduled,Pair,1,'context',writer,ctrl['context'],emit,nr,limit)
        req(core.chemistry.tick==240 and len(writer.rows)==8 and writer.fact_bank.counts()['events']==24,'actual native wave and fact acquisition')
        pin=nr.digest(core);counts=writer.fact_bank.counts();native=tb.trace_digest(writer.ro)
        emit(dict(stage='anchor',clock=240,owner=pin,bank=capture_bank(writer.ro).digest(),sidecar=writer._digest_rows(),fact_counts=counts,index_counts=writer.index.counts(),trace_digest=native))
        idx=EvidenceIndex(writer.fact_registry);scope_pin=idx.source_pin
        def optimized():
            @contextlib.contextmanager
            def scope():
                with idx.active(),rw.sw.hook(writer.fact_bank,'read_scope',lambda owner,lease:MemoBasisReadScope(writer.fact_bank,owner,lease)):
                    yield
            return scope()
        def eval(keys,tag,mode):
            manager=optimized()if mode=='optimized'else contextlib.nullcontext()
            begin=time.perf_counter()
            with manager:
                out=orig.panel(core,Flat,[mapping[k]for k in keys],ids,nr,observe,GenerationCase,score_raw,tag,mode,ctrl[mode],emit,limit,max_tokens=2)
            elapsed=time.perf_counter()-begin
            req(nr.digest(core)==pin and writer.fact_bank.counts()==counts and tb.trace_digest(writer.ro)==native and not writer.fact_registry._issued and '_qualify'not in vars(writer.fact_registry) and 'read_scope'not in vars(writer.fact_bank),'owner/trace/permit/scope restored')
            return out,elapsed
        def pair(keys,tag):
            base,dt=eval(keys,tag,'base');fast,ft=eval(keys,tag,'optimized')
            fields=('actual','ranks','receipts','events','scoped','owner_after','sidecar_after','clone_sha')
            mismatches=[(k,f)for k in keys for f in fields if base[k][f]!=fast[k][f]]
            emit(dict(stage='parity',tag=tag,keys=keys,comparisons=len(keys)*len(fields),mismatches=mismatches,base_seconds=dt,optimized_seconds=ft,actual_owner=pin,trace_digest=native))
            req(not mismatches,'actual complete native parity mismatch')
        held=[r['key']for r in rows if r['split']in ('held_wrapper','held_inverse_combo')]
        neg=[r['key']for r in rows if r['split']=='negative']
        pair(held,'held');pair(neg,'negative')
        qkey='held-0-0-giver';qrec=writer.receipts[qkey][1];writer.registry.revoke(qrec.occurrence_id)
        emit(dict(stage='revoke_query',source=qkey,occurrence=qrec.occurrence_id))
        pair([qkey],'revoked-query')
        fr=writer.fact_registry.sources;recs=[r for r in fr._occ.values()if r.source_id=='fact-north archive-1-0']
        req(len(recs)==3,'predeclared independent fact source');fr.revoke(recs[0].occurrence_id)
        emit(dict(stage='revoke_fact',source=recs[0].source_id,occurrence=recs[0].occurrence_id))
        pair(['held-0-1-giver','held-1-1-giver'],'revoked-fact-and-sibling')
        emit(dict(stage='terminal',status='COMPLETE',seed=a.seed,train_ticks=240,final_owner=pin,rows=len(writer.rows),captures=counts,index_rebuilds=idx.rebuilds,index_probes=idx.probes,index_examined=idx.examined,qualifier_source_pin=scope_pin,read_source_pin=MemoBasisReadScope._candidate_sha,wall_s=time.monotonic()-start,release_permitted=False))
    finally:
        if writer is not None:writer.close()
        core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=(3101,3119),required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve()
    with a.out.open('x')as f:
        def emit(r):
            line=json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n';req(f.tell()+len(line)<=450*1024**2,'raw evidence cap');f.write(line);f.flush()
        try:
            with rb.scope()as pin:a.observer_pin=pin;run(a,emit)
        except BaseException as e:emit(dict(stage='terminal',status='FAIL',seed=a.seed,error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=='__main__':main()
