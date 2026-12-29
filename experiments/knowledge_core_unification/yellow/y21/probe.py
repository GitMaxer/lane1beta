"""A72 on exact common fact-native integration; one fresh process per arm."""
import argparse,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import role_native_pilot as orig
import relation_preflight as prep
import relation_writer as rw
import relation_query as rq
import panel as rp
import margin_guard as mg
import leaf as el
import recovery_bridge as rb
from pilot_scope import capture_bank
from ziwago.organism.trainer_handoff import data_sha256

def req(x,m):
    if not x:raise RuntimeError(m)

def run(a,emit):
    req(all(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==h for m,h in (prep.PINS|orig.PINS|rq.PINS|rw.PINS).items()),'exact shared native helpers')
    torch,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
    from ziwago.cortex import spiking_language as sl
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    start=time.monotonic()
    def limit():
        req(time.monotonic()-start<2100 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and orig.ar.available()>=1245184,'bounded fresh owner')
    core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False);writer=None
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
        events=rp.source_panel();facts=rp.observed_facts();rows=prep.freeze(core,events,facts);mapping={r['key']:r for r in rows}
        held=[r for r in rows if r['split'] in ('held_wrapper','held_inverse_combo')]
        negatives=[r for r in rows if r['split']=='negative']
        req(len(held)==16 and len(negatives)==6,'fixed held and negatives')
        initial=nr.digest(core)
        emit(dict(stage='start',seed=a.seed,regime=a.guard,owner=initial,source=orig.ar.RUNTIME,observer_repair=a.observer_pin,cases=rows,source_declaration=[e.declare()for e in events],execution_permitted=False))
        writer=el.EventWriter(core,events,facts,a.guard);ctrl={m:el.EventQuery(core,writer,m,emit)for m in ('context','fact')}
        def panel(rows,tag,mode,max_tokens=2):
            return orig.panel(core,Flat,rows,ids,nr,observe,GenerationCase,score_raw,tag,mode,ctrl.get(mode),emit,limit,max_tokens=max_tokens)
        baseline=panel(held,'stock-initial','stock')
        ah,body=orig.anchor(core,rows,[e.declare()for e in events],baseline,nr,a.seed)
        emit(dict(stage='initial_anchor',sha256=ah,body=body))
        initial_wrong=all(r['exact'] is False and r['ranks'] and r['ranks'][0]['eventful']for r in baseline.values())
        req(nr.digest(core)==initial and core.chemistry.tick==0,'pristine owner')
        if not initial_wrong:
            emit(dict(stage='terminal',status='NOT_ACCEPTED',reason='pristine held not all eventful wrong',training_started=False,release_permitted=False));return
        guard=mg.Guard("protect",emit);original_scope=orig.ar.PositionScope;original_update=sl._update_projector
        for wave in range(1,4):
            scheduled=[mapping[e.source_id]for e in rp.native_schedule(events,wave)]
            def factory(loop,mode,cap=None,eos=50256):
                scope=original_scope(loop,mode,cap,eos);guard.attach(scope,loop,original_update);return scope
            try:
                with orig.ar.hook(orig.ar,'PositionScope',factory),orig.ar.hook(sl,'_update_projector',guard):
                    orig.train_wave(core,Flat,scheduled,Pair,wave,'context',writer,ctrl['context'],emit,nr,limit)
            finally:guard.detach()
            req(core.chemistry.tick==240*wave,'actual A72 clock')
            emit(dict(stage='wave_anchor',wave=wave,owner=nr.digest(core),clock=core.chemistry.tick,bank=capture_bank(writer.ro).digest(),sidecar=writer._digest_rows(),fact_counts=writer.fact_bank.counts(),index_counts=writer.index.counts()))
        post=nr.digest(core);counts=writer.fact_bank.counts();req(counts['events']==72 and not counts['quarantined'],'72 observed captures')
        panels={}
        for m in ('context','fact'):
            p=panel(held,'post-A',m)
            panels[m]=dict(wrapper=sum(r['exact'] for r in p.values()if r['split']=='held_wrapper'),inverse=sum(r['exact']for r in p.values()if r['split']=='held_inverse_combo'),pairs=sum(bool(p[f'held-0-{i}-giver']['exact'] and p[f'held-1-{i}-giver']['exact'])for i in range(4)),eventless=sum(r['actual']['eventless_decisions'] for r in p.values()),exact=sum(r['exact']for r in p.values()))
        bad=panel(negatives,'negative','fact')
        def authority(r):return any(x['stage']=='relation_apical' and x['trace_status']=='unique'for x in r['scoped'])
        req(not any(authority(r)for r in bad.values()),'negative obtained fact authority')
        req(nr.digest(core)==post and writer.fact_bank.counts()==counts,'read-only fact state')
# Current query context revoke and sibling; independent stored row context revoke.
        qkey='held-0-0-giver';sibling='held-1-0-giver'
        r=writer.receipts[qkey][1];writer.registry.revoke(r.occurrence_id)
        emit(dict(stage='revocation',kind='query_context',source=qkey,receipt=r.occurrence_id,sibling=sibling,registry_epoch=writer.registry.epoch))
        p=panel([mapping[qkey],mapping[sibling]],'query-revoked','fact')
        def selected(r):return any(x['stage']=='relation_selected'and x['authority']for x in r['scoped'])
        req(not selected(p[qkey])and not authority(p[qkey]),'current location-only revocation refuses leaf')
        probe='held-0-1-giver';other='held-1-1-giver'
        leaf=writer.leaves[probe][0]
        rows_match=[r for r in writer.rows if r.receipt.key==leaf.key];req(len(rows_match)==1,'actual acquired event row')
        row_source=rows_match[0].receipt.source_id;ctx=writer.leaves[row_source][1];writer.leaf_registry.revoke(ctx.occurrence_id)
        emit(dict(stage='revocation',kind='stored_context',source=row_source,receipt=ctx.occurrence_id,query=probe,sibling=other,registry_epoch=writer.leaf_registry.epoch))
        p=panel([mapping[probe],mapping[other]],'stored-revoked','fact')
        req(not selected(p[probe])and not authority(p[probe]),'stored context revocation refuses eligible row')
        req(nr.digest(core)==post and writer.fact_bank.counts()==counts,'revocation leaves native owner and traces intact')
        emit(dict(stage='terminal',status='COMPLETE',seed=a.seed,regime=a.guard,panels=panels,train_ticks=720,final_owner=post,rows=len(writer.rows),captures=counts,wall_s=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,release_permitted=False))
    finally:
        if writer is not None:writer.close()
        core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=(3203,3217),required=True);p.add_argument('--guard',choices=el.MODES,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.repo=a.repo.resolve();a.assets=a.assets.resolve()
    with a.out.open('x')as f:
        def emit(r):
            line=json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n';req(f.tell()+len(line)<=450*1024**2,'raw evidence cap');f.write(line);f.flush()
        try:
            with rb.scope() as pin:
                a.observer_pin=pin
                run(a,emit)
        except BaseException as e:emit(dict(stage='terminal',status='FAIL',seed=a.seed,regime=a.guard,error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=='__main__':main()
