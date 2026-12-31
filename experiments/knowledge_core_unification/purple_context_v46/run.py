"""P46: factor independent source knowledge, learned access and SON reflection."""
import argparse,contextlib,importlib.util,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('p45',ROOT/'purple_context_v45/run.py');p45=importlib.util.module_from_spec(spec);spec.loader.exec_module(p45)
p19=p45.p19;p27=p45.p27;p42=p45.p42
MODES=('qualified','observed','observed_son')

def evidence_state(core,writer,query):
    # Categorical independent authorities, NOT a calibrated probability or answer.
    if not p45.row_authorized(core,writer,query):return 'NO_CURRENT_ROW','NOT_CHECKED'
    sid=query.event.source_id;status,permit=writer.qualify_fact(sid)
    if permit is None:return status,'NOT_CHECKED'
    try:
        if status!='QUALIFIED' or not writer.current_fact(sid,permit):return 'STALE_FACT_PERMIT','NOT_CHECKED'
        cue=writer.cues.get(sid)
        if cue is None:return 'NO_CURRENT_CUE','NOT_CHECKED'
        v=writer.index.read(writer.ro,cue,query.lease,query.selected)
        if not writer.current_fact(sid,permit):return 'STALE_FACT_PERMIT','NOT_CHECKED'
        if v.status=='OBSERVED' and v.row!=query.selected.receipt.row:return 'QUALIFIED','ROW_MISMATCH'
        return 'QUALIFIED',v.status
    finally:writer.fact_registry.release(permit)

def cap_for(state,mode):
    fact,edge=state
    if fact!='QUALIFIED':return 20
    # Only genuinely absent learned edge is admitted in relaxed arm, never conflict/refutation.
    return 4 if edge=='OBSERVED' or (mode=='qualified' and edge=='UNKNOWN') else 20

def son_inputs(state):
    fact,edge=state
    drive=.25 if fact=='QUALIFIED' and edge=='OBSERVED' else .65 if fact=='QUALIFIED' and edge=='UNKNOWN' else 1.
    conflict=1. if fact=='CONFLICT' or edge in ('CONFLICT','REFUTED','ROW_MISMATCH') else 0.
    return drive,conflict

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=(2963,2971,3011),required=True);p.add_argument('--credit',choices=('dose','stock'),required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seconds',type=int,default=1500);a=p.parse_args()
    p19.req(not a.out.exists() and not a.out.with_suffix('.waves.jsonl').exists(),'unique disposable output')
    a.assets=a.assets.resolve();a.repo=a.repo.resolve();a.route='context';a.waves=6;a.eval_each=False;a.recovery=False;p19.train_wave=p27.train_wave
    old_schedule=p19.rp.native_schedule;old_assay=p19.assay;panels={};ledgers={}
    def schedule(es,w):return old_schedule(es,((w-1)%3)+1)
    def assay(core,Flat,rows,writer,query,mode,nr,observe,GenerationCase,score_raw,tag,guard,targets,recovery=0,release=False):
        if tag not in ('A6','negative'):return old_assay(core,Flat,rows,writer,query,mode,nr,observe,GenerationCase,score_raw,tag,guard,targets,recovery,release)
        owner=nr.digest(core);orig=core._present_language_window;gen=core.pure_neural_generate_response;son=core.son_column;reset=son.reset_for_new_stimulus;reflect=son.observe_and_reflect_step
        result=None
        for variant in ('stock',*MODES):
            calls=[]
            def generate(*args,**kwargs):
                calls.append(dict(pre=[],windows=[],reflections=[]));return gen(*args,**kwargs)
            def reset_son(vec,initial_epistemic_drive=1.):
                p19.req(calls and not calls[-1]['pre'] and initial_epistemic_drive==1.,'exact native predecode entry')
                state=evidence_state(core,writer,query);res=float(core.last_ca3_top1_resonance);p19.req(math.isfinite(res),'finite native CA3 resonance')
                drive,conflict=son_inputs(state) if variant=='observed_son' else (1.,0.)
                r=reset(vec,initial_epistemic_drive=drive);p19.req(float(son.epistemic_drive)==drive,'native SON initialization')
                calls[-1]['pre'].append(dict(fact=state[0],edge=state[1],resonance=res,stock_uncertainty=round(max(0.,1.-min(1.,res/.55)),4),drive=drive,conflict=conflict));return r
            def window(*args,**kwargs):
                p19.req(calls and calls[-1]['pre'] and kwargs.get('cortical_learning') is False and kwargs.get('extra_windows')==0,'actual native read-only window')
                state=evidence_state(core,writer,query);pre=calls[-1]['pre'][0];p19.req(state==(pre['fact'],pre['edge']),'current authority unchanged across native query')
                cap=20 if variant=='stock' else cap_for(state,variant);before=int(core.chemistry.tick)
                with p42.cap_scope(core,float(cap)):r=orig(*args,**kwargs)
                delta=int(core.chemistry.tick)-before;p19.req(delta==4,'fixed physical decoder window');calls[-1]['windows'].append(dict(cap=cap,ticks=delta));return r
            def reflect_son(*args,**kwargs):
                p19.req(calls and calls[-1]['pre'] and kwargs.get('learn') is False and kwargs.get('domain_conflict_energy')==0.,'actual native read-only SON reflection')
                pre=calls[-1]['pre'][0];before=float(son.epistemic_drive)
                kwargs['domain_conflict_energy']=pre['conflict'];v=reflect(*args,**kwargs)
                calls[-1]['reflections'].append(dict(drive_before=before,drive_after=float(v.son_epistemic_drive),dissonance=float(v.son_cognitive_dissonance),confidence=float(v.son_confidence),free_energy=float(v.son_free_energy_F),motor_stop=bool(v.son_motor_stop_triggered)))
                return v
            name=tag if variant=='stock' else tag+'_'+variant
            with contextlib.ExitStack() as h:
                for obj,attr,fn in ((core,'pure_neural_generate_response',generate),(core,'_present_language_window',window),(son,'reset_for_new_stimulus',reset_son),(son,'observe_and_reflect_step',reflect_son)):
                    h.enter_context(p19.ar.hook(obj,attr,fn))
                q=old_assay(core,Flat,rows,writer,query,mode,nr,observe,GenerationCase,score_raw,name,guard,targets,recovery,release)
            p19.req(nr.digest(core)==owner and len(calls)==len(q) and all(len(c['pre'])==1 and len(c['windows'])==len(z['ranks'])for c,z in zip(calls,q)),'exact restored owner and native decoder/SON inventory')
            if variant=='stock':result=q
            else:panels[name]=q
            ledgers[name]=calls
        return result
    p19.rp.native_schedule=schedule;p19.assay=assay
    try:r=p19.run(a)
    finally:p19.rp.native_schedule=old_schedule;p19.assay=old_assay
    r['variant']='native_fact_access_son_factor';r['panels'].update(panels);r['epistemic_receipts']=ledgers
    a.out.write_text(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.credit,flush=True)
if __name__=='__main__':main()
