"""Actual native projector write-time contrast observer and bounded training-only intervention."""
import argparse,collections,hashlib,inspect,json,math,time
from pathlib import Path
import torch
from probe import clock,sha,PIN
from drift_run import state
from independent_run import fresh_setup,with_cap,train_arm,Gate,edit,rc,lr
from actual import probe
from ziwago.organism.trainer_handoff import runtime_source_sha256
G,Q,P,EOS=11376,5897,3108,50256
TRACK=(G,Q,P,EOS)
PHASES=('onset','continuation','eos')

def phase(st):return 'eos' if st['target']==EOS else 'onset' if st['pos']==0 else 'continuation'

def proposals(x,read,d,rv):
    """Equal-norm guard and angle-matched control; no labels beyond training contrast."""
    a=x.double();v=read.double();d=d.double();n=float(a.norm());dn=float(d.norm())
    if not n>1e-12 or not dn>1e-12:return x,x,dict(accepted=False,reason='norm')
    e=d/dn;z=a-(a@e)*e;zn=float(z.norm())
    if zn/n<.5:return x,x,dict(accepted=False,reason='angle')
    guard=z*(n/zn);cos=float((a@guard)/(n*n));sin=max(0.,1-cos*cos)**.5
    u=a/n;t=guard/n-cos*u
    if float(t.norm())<1e-10:return x,x,dict(accepted=False,reason='zero_angle')
    t=t/t.norm();sh=rv.double();sh=sh-(sh@u)*u-(sh@t)*t
    if float(sh.norm())<1e-9:return x,x,dict(accepted=False,reason='sham_rank')
    sham=n*(cos*u+sin*sh/sh.norm())
    dot=float(v@a);gdot=float(v@guard);sdot=float(v@sham)
    if dot<=1e-12 or min(gdot,sdot)<.5*dot:return x,x,dict(accepted=False,reason='current_credit',original_dot=dot,guard_dot=gdot,sham_dot=sdot)
    g=guard.to(x);s=sham.to(x)
    assert abs(float(g.double().norm())/n-1)<2e-6 and abs(float(s.double().norm())/n-1)<2e-6
    assert abs(float(a@g.double())/(n*n)-float(a@s.double())/(n*n))<2e-6
    return g,s,dict(accepted=True,cos=cos,current_dot_ratio=[gdot/dot,sdot/dot],guard_orthogonal_residual=float(g.double()@d))

def refs_from(c,ref):
    l=c.spiking_language_loop;w=l.w_projector;result={}
    for mode in ('factor','off'):
        pair=[next(q for q in ref['before'] if q['source_mode']==mode and q['i']==i) for i in (0,3)]
        assert pair[0]['history']==pair[1]['history'] and all(q['lease_owner']==q['expected_owner'] for q in pair)
        xs=[]
        for q,t in zip(pair,(G,Q)):
            z=q['distributions'][0];assert q['expected'][0]==t and z['fresh'] and z['pos']==0 and not z['prefix']
            x=torch.tensor(z['read'],dtype=w.dtype);assert sha(x@w)==z['full_logit_sha'];xs.append(x)
        result[mode]=xs[0].double()-xs[1].double()
    qs=[q for q in ref['base']['teacher'] if not q['history']]
    pair=[next(q for q in qs if q['targets'][0]==t) for t in (G,Q)]
    xs=[]
    for q in pair:
        z=q['rows'][0];assert z['pos']==0 and z['fresh'] and not z['prefix']
        x=l.decoder_input(torch.tensor(z['features'],dtype=w.dtype));xs.append(x)
    result['literal_teacher']=xs[0].double()-xs[1].double()
    return result

class Observer:
    def __init__(self,l,refs,mode,seed,selected):
        self.l=l;self.refs=refs;self.mode=mode;self.selected=set(selected);self.rows=[]
        self.cols=[l.token_to_col[t] for t in TRACK]
        self.rv=torch.randn(l.w_projector.shape[0],generator=torch.Generator().manual_seed(7000+seed),dtype=torch.float64)
    def margins(self,w):
        return {k:[float(d@(w[:,0]-w[:,j])) for j in (1,2)] for k,d in self.refs.items()}
    def write(self,orig,w,x,e,gain,kw,st,read):
        assert w is self.l.w_projector and x.ndim==1 and e.ndim==1
        opt=kw.get('optimizer','sgd');wd=float(kw.get('weight_decay',0.));gain=float(gain)
        b=w[:,self.cols].detach().double();prec=self.margins(b);p=phase(st);u=x;meta=dict(accepted=False,reason='stock_or_phase')
        ee=e[self.cols].detach().double()
        # Explicitly refuse untested adaptive optimizer or decay in candidate, and in this fixed source protocol.
        assert opt=='sgd' and wd==0.,(opt,wd)
        d=self.refs['factor'];would=[gain*float(d@x.double())*float(ee[0]-ee[j]) for j in (1,2)]
        if p in self.selected and min(would)<-1e-8 and self.mode!='stock':
            a,z,meta=proposals(x,read,d,self.rv);u=a if self.mode=='guard' else z
        r=orig(w,u,e,gain,**kw);af=w[:,self.cols].detach().double();post=self.margins(af)
        ds={k:[post[k][j]-prec[k][j] for j in range(2)] for k in prec}
        formula={k:[gain*float(v@u.double())*float(ee[0]-ee[j]) for j in (1,2)] for k,v in self.refs.items()}
        residual=max(abs(ds[k][j]-formula[k][j]) for k in ds for j in range(2))
        assert residual<1e-5,residual
        self.rows.append(dict(wave=st['wave'],i=st['i'],pos=st['pos'],target=st['target'],phase=p,gain=gain,optimizer=opt,weight_decay=wd,read_sha=sha(read),original_direction_sha=sha(x),actual_direction_sha=sha(u),before=prec,after=post,delta=ds,formula=formula,formula_residual=residual,original_factor_delta=would,control=meta,original_norm=float(x.double().norm()),direction_norm=float(u.double().norm()),native_update_norm=float(r[1]),selected_delta_norm=float((af-b).norm())))
        return r

def run(a):
    with_cap();refpath=a.raw/f'fresh_{a.seed}_stock.json';ref=json.loads(refpath.read_text())['result']
    o,c,base,_,hf,owners,data,positions,wt,anchor,B=fresh_setup(a,a.seed);pre=state(c)
    assert json.loads(json.dumps(base,ensure_ascii=False,allow_nan=False))==ref['base'] and pre==ref['pre_state']
    l=c.spiking_language_loop;refs=refs_from(c,ref);assert state(c)==pre
    selected=[] if a.mode=='stock' else json.loads(a.selection.read_text())['selected_phases']
    assert a.mode=='stock' or selected
    ob=Observer(l,refs,a.mode,a.seed,selected);old=rc.training
    start=clock(c)
    rc.training=edit(old,[("r=orig(weights,x,error,float(gain)*factor if factor!=1 else gain,**kw)","r=observer.write(orig,weights,x,error,float(gain)*factor if factor!=1 else gain,kw,state,features)")],"actual-w-credit-observer",dict(observer=ob))
    try:tr=train_arm(o,c,hf,owners,data,base,Gate('stock'))
    finally:rc.training=old
    tr_ticks=clock(c)-start;post=state(c)
    assert post['owners_sha']==pre['owners_sha'] and post['vocab_sha']==pre['vocab_sha']
    assert len(ob.rows)==len(tr['updates'])==len([q for q in tr['native_learning'] if q['loss_status']=='scored'])
    for row,t,u in zip(ob.rows,tr['updates'],[q for q in tr['native_learning'] if q['loss_status']=='scored']):
        assert (row['wave'],row['i'],row['pos'],row['target'])==(t['wave'],t['i'],t['pos'],t['target'])==(u['wave'],u['i'],u['pos'],u['target']) and row['native_update_norm']==t['actual_update_norm']
    for k in refs:
        for i in range(2):
            assert abs(sum(z['delta'][k][i] for z in ob.rows)-(ob.rows[-1]['after'][k][i]-ob.rows[0]['before'][k][i]))<1e-8
    if a.mode=='stock':
        assert post==ref['post_state']
        assert json.loads(json.dumps(tr,ensure_ascii=False,allow_nan=False))==ref['training']
        after=ref['after'];controls=ref['controls'];panel_ticks=0
    else:
        after=lr.panel(o,c,hf,owners,data,positions,base,a.seed,['off','factor'],'after')
        controls=[probe(o,c,'emit ordered literal '+x['word'],x['alternative']+[EOS],hist,False,max_tokens=8) for x in base['cases'] for hist in ((),('outside weather',),('unrelated note','ambient silence','quiet background'))]
        assert state(c)==post;panel_ticks=sum(q['ticks'] for q in after+controls)
    def qrow(q):
        z=q['distributions'][0];return dict(i=q['i'],source_mode=q['source_mode'],kind=q['kind'],context_kind=q['context_kind'],expected=q['expected'],owner=q['lease_owner'],decoder=q['decoder'],byte_complete=q['byte_complete'],fresh=z['fresh'],rank=z.get('rank'),argmax=z['decision_argmax'],ids=z['ids'],logits=z['logits'],full_logit_sha=z['full_logit_sha'])
    # retain before/after metrics without population vectors.
    return dict(seed=a.seed,mode=a.mode,source=PIN,source_digest=runtime_source_sha256(),stock_archive_sha256=hashlib.sha256(refpath.read_bytes()).hexdigest(),selected=selected,pre_state=pre,post_state=post,ref_sha={k:sha(v) for k,v in refs.items()},rows=ob.rows,physical_ticks=base['physical_ticks']+wt+tr_ticks+sum(q['ticks'] for q in anchor['rows'])+panel_ticks,sll=int(l.total_updates),role_training_ticks=tr_ticks,panel_ticks=panel_ticks,after=[qrow(q) for q in after],controls=[dict(source=q['source'],history=q['history'],targets=q['targets'],decisions=q['decisions'],complete=q['complete']) for q in controls],negative_owner_count=sum(q['lease_owner'] is not None for q in after if q['kind']=='negative'),archived_panel=a.mode=='stock')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=(302,304),required=True);p.add_argument('--mode',choices=('stock','guard','sham'),required=True);p.add_argument('--selection',type=Path);a=p.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);a.assets=a.assets.resolve();a.raw=a.raw.resolve();a.out=a.out.resolve();a.dir=a.raw
 r=run(a);f=a.out/f'{a.seed}_{a.mode}.json';f.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.mode,r['physical_ticks'],r['sll'],len(r['rows']),hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
