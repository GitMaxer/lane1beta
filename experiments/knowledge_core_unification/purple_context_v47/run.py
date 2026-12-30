"""P47: bounded native predecoder context scout, equal physical controls."""
import argparse,contextlib,importlib.util,json,math
from pathlib import Path
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('p46',ROOT/'purple_context_v46/run.py');p46=importlib.util.module_from_spec(spec);spec.loader.exec_module(p46)
p19=p46.p19;p27=p46.p27;p42=p46.p42;p45=p46.p45
MODES=('observed','repeat','context_scout','sham_scout')
ANGLE=.65

def scout_vectors(q,residual,mode):
    p19.req(mode in ('repeat','context_scout','sham_scout') and q.shape==residual.shape==(64,) and q.dtype==residual.dtype==torch.float32 and bool(torch.isfinite(q).all() and torch.isfinite(residual).all()),'current source vectors')
    n=q.norm();p19.req(float(n)>1e-8,'nonzero selected anchor');u=q/n
    t=residual-torch.dot(residual,u)*u;z=torch.zeros_like(u);z[int(u.abs().argmin())]=1;z=z-torch.dot(z,u)*u
    p19.req(float(t.norm())>1e-6 and float(z.norm())>1e-6,'nondegenerate matched tangent')
    t=F.normalize(t,dim=0);z=F.normalize(z,dim=0)
    p19.req(abs(float(torch.dot(t,z)))<.999,'independent sham tangent')
    if mode=='repeat':return q
    v=t if mode=='context_scout'else z
    out=F.normalize(math.cos(ANGLE)*u+math.sin(ANGLE)*v,dim=0)*n
    p19.req(abs(float(torch.dot(F.normalize(out,dim=0),u))-math.cos(ANGLE))<2e-6 and abs(float(out.norm()-n))<2e-6*max(1.,float(n)),'same normative angle and norm')
    return out

def authorized_proposal(core,writer,query,q):
    fact,edge=p46.evidence_state(core,writer,query)
    if fact!='QUALIFIED' or edge not in ('OBSERVED','UNKNOWN'):return (fact,edge),None
    p=query.source_scope.resolve_selected(core,q)
    if p is None or not query.source_scope.validate_current(core,p):return ('STALE_PROPOSAL','NOT_CHECKED'),None
    return (fact,edge),p

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=(2963,2971,3011),required=True);p.add_argument('--credit',choices=('dose','stock'),required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seconds',type=int,default=1500);a=p.parse_args()
    p19.req(not a.out.exists() and not a.out.with_suffix('.waves.jsonl').exists(),'unique disposable output')
    a.assets=a.assets.resolve();a.repo=a.repo.resolve();a.route='context';a.waves=6;a.eval_each=False;a.recovery=False;p19.train_wave=p27.train_wave
    old_schedule=p19.rp.native_schedule;old_assay=p19.assay;panels={};ledgers={}
    def schedule(es,w):return old_schedule(es,((w-1)%3)+1)
    def assay(core,Flat,rows,writer,query,mode,nr,observe,GenerationCase,score_raw,tag,guard,targets,recovery=0,release=False):
        if tag not in ('A6','negative'):return old_assay(core,Flat,rows,writer,query,mode,nr,observe,GenerationCase,score_raw,tag,guard,targets,recovery,release)
        origin=nr.digest(core);orig=core._present_language_window;gen=core.pure_neural_generate_response;seq=core._prepare_language_sequence;step=core._single_tick_cortical_step
        result=old_assay(core,Flat,rows,writer,query,mode,nr,observe,GenerationCase,score_raw,tag,guard,targets,recovery,release)
        for variant in MODES:
            calls=[]
            def generate(*args,**kwargs):
                calls.append(dict(pre=[],windows=[]));return gen(*args,**kwargs)
            def sequence(q,poles=None,**kwargs):
                p19.req(calls and not calls[-1]['pre'] and kwargs.get('fast') is True and len(poles)==1 and poles[0] is q,'one actual native predecoder pointer')
                state,p=authorized_proposal(core,writer,query,q);scout=p is not None and variant!='observed';planned=[q]
                if scout:
                    pulse=scout_vectors(q,p.context_residual64,variant);planned=[q,pulse,q]
                motor=F.normalize(torch.roll(q,shifts=1,dims=-1),p=2,dim=-1);expected=[*planned,motor];seen=[];before=int(core.chemistry.tick)
                def physical(x,*args,**kw):
                    i=len(seen);p19.req(i<len(expected) and torch.equal(x,expected[i]),'exact actual predecoder physical input sequence')
                    start=int(core.chemistry.tick);r=step(x,*args,**kw);end=int(core.chemistry.tick);p19.req(end==start+1,'real physical scout tick')
                    seen.append(dict(ticks=end-start,cosine=float(torch.dot(F.normalize(x,dim=0),F.normalize(q,dim=0))),norm=float(x.norm()),same_anchor=bool(torch.equal(x,q))));return r
                with p19.ar.hook(core,'_single_tick_cortical_step',physical):r=seq(q,planned,**kwargs)
                p19.req(len(seen)==len(expected) and int(core.chemistry.tick)-before==len(expected),'actual equal scout budget')
                p19.req(p is None or query.source_scope.validate_current(core,p),'source still current after actual scout')
                calls[-1]['pre'].append(dict(fact=state[0],edge=state[1],scout=scout,ticks=len(seen),inputs=seen));return r
            def window(*args,**kwargs):
                p19.req(calls and calls[-1]['pre'] and kwargs.get('cortical_learning') is False and kwargs.get('extra_windows')==0,'actual read-only decoder window')
                state=p46.evidence_state(core,writer,query);pre=calls[-1]['pre'][0];p19.req(state==(pre['fact'],pre['edge']),'current independent state unchanged')
                cap=p46.cap_for(state,'observed');before=int(core.chemistry.tick)
                with p42.cap_scope(core,float(cap)):r=orig(*args,**kwargs)
                ticks=int(core.chemistry.tick)-before;p19.req(ticks==4,'fixed physical decoder window');calls[-1]['windows'].append(dict(cap=cap,ticks=ticks));return r
            name=tag+'_'+variant
            with contextlib.ExitStack()as h:
                for obj,attr,fn in ((core,'pure_neural_generate_response',generate),(core,'_prepare_language_sequence',sequence),(core,'_present_language_window',window)):
                    h.enter_context(p19.ar.hook(obj,attr,fn))
                q=old_assay(core,Flat,rows,writer,query,mode,nr,observe,GenerationCase,score_raw,name,guard,targets,recovery,release)
            p19.req(nr.digest(core)==origin and len(calls)==len(q) and all(len(c['pre'])==1 and len(c['windows'])==len(z['ranks'])for c,z in zip(calls,q)),'exact restored native owner and physical decoder ledger')
            panels[name]=q;ledgers[name]=calls
        return result
    p19.rp.native_schedule=schedule;p19.assay=assay
    try:r=p19.run(a)
    finally:p19.rp.native_schedule=old_schedule;p19.assay=old_assay
    r['variant']='native_source_context_scout';r['panels'].update(panels);r['scout_receipts']=ledgers
    a.out.write_text(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.credit,flush=True)
if __name__=='__main__':main()
