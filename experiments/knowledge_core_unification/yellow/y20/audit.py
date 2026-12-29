"""Independent native A72 audit plus NumPy causal source history reconstruction."""
import argparse,hashlib,importlib.util,inspect,json,math,textwrap
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[1]/'y08'/'audit.py'
PIN='b3a0bf9ab913651d253b20ea7d444386fe31e38e0a6dddaed715524de969b4a3'
if hashlib.sha256(P.read_bytes()).hexdigest()!=PIN:raise RuntimeError('exact completed Y08 audit required')
spec=importlib.util.spec_from_file_location('y08_history_independent_reference',P);base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
req,sha=base.req,base.sha
MODES=('stock_direction','contrast','sham','same_context')
def norm(v):return v/np.linalg.norm(v)
def history_check(r,x,z,e,source,decl,history,stats,mode):
    req(r['stage']=='history_credit'and r['mode']==mode and r['source']==source and r['role']=='ONSET','actual source history')
    d=decl[source];a=d['cue'];b=d['context']
    req(d['split']=='train'and d['source_status']=='witnessed'and d['operation']=='partner'and d['raw_sha256']==sha(d['prompt'].encode()),'independent exact source raw')
    for s in (a,b):req(d['prompt'].encode()[s['start']:s['end']].decode()==s['literal'],'actual literal span')
    req(r['cue']==source+':cue:'+str(a['start'])and r['context']==source+':context:'+str(b['start']),'current actual source receipt')
    req(np.array_equal(base.arr(r['error']),e.numpy())and sha(base.arr(r['error']).tobytes())==r['native_error_sha'],'actual captured CE bytes')
    ticks=r['ticks'];req(ticks and ticks==list(range(ticks[0],ticks[-1]+1))and (not history or ticks[0]>history[-1]['tick']),'strict physical chronology')
    key=tuple(d['address']);ctx=b['literal'];tick=ticks[-1];u=norm(x.astype(np.float64))
    same=[v for v in history if v['key']==key];op=[v for v in same if v['ctx']!=ctx and v['source']!=source and v['raw']!=d['raw_sha256']]
    prior=op[-1]if op else None
    ctrl=None
    if prior:
        cs=[v for v in same if v['ctx']==ctx]
        if cs:ctrl=min(cs,key=lambda v:(abs((tick-v['tick'])-(tick-prior['tick'])),-v['tick']))
    def tangent(v):
        if not v:return None
        q=u-norm(v['x'].astype(np.float64));q-=float(q@u)*u
        return norm(q) if np.linalg.norm(q)>1e-8 else None
    real=tangent(prior);random=np.zeros_like(u);random[np.argmin(np.abs(u))]=1;random-=float(random@u)*u;random=norm(random)
    if real is None or abs(float(random@real))>=.999:real=None;random=None
    other=tangent(ctrl) if real is not None else None
    dirs={'contrast':(prior,real),'sham':(prior,random),'same_context':(ctrl,other)}
    common=all(v[1]is not None for v in dirs.values());req(common==r['common'],'same prospective common support')
    for m,(p,y)in dirs.items():
        rec=r['proposals'][m]
        if y is None:req(rec is None,'unavailable source direction');continue
        req(rec['prior']==p['event']and rec['prior_tick']==p['tick']and rec['dose']==.125 and np.max(np.abs(base.arr(rec['direction'])-y))<2e-6,'independent prior identity and tangent')
        stats[m+'_proposals']+=1
    want=x if not common or mode=='stock_direction'else ((u+.125*dirs[mode][1])*np.linalg.norm(x.astype(np.float64))/math.sqrt(1+.125**2)).astype(np.float32)
    req(np.max(np.abs(want-z))<=2e-6*max(1.,np.linalg.norm(x)),'independent matched angle and dose')
    delta=abs(float(np.linalg.norm(z.astype(np.float64))/np.linalg.norm(x.astype(np.float64))-1));req(delta<2e-6,'same feature norm')
    stats['history_common']+=int(common);stats['history_changed']+=int(not np.array_equal(x,z))
    if common:
        v=norm(prior['x'].astype(np.float64));zunit=z.astype(np.float64)/np.linalg.norm(x.astype(np.float64))
        stats['common_opposite_cos_sum']+=float(v@u)
        stats['common_opposite_coupling_sum']+=float(v@zunit)
        stats['common_current_coupling_sum']+=float(u@zunit)
        stats['common_opposite_coupling_reduced']+=int(float(v@zunit)<float(v@u)-1e-8)
        m=norm(ctrl['x'].astype(np.float64))
        stats['common_same_context_cos_sum']+=float(m@u)
        stats['common_same_context_coupling_sum']+=float(m@zunit)
    stock=r['same_state_stock_rounded_norm'];applied=r['native_applied_norm']
    req((stock is not None)==common,'actual rounded counterfactual only on common support')
    if common:
        rel=abs(stock-applied)/max(stock,applied,1e-30);req(abs(stock-applied)<=1e-7+3e-5*max(stock,applied),'actual rounded budget')
        stats['max_same_state_rounded_relative_error']=max(stats['max_same_state_rounded_relative_error'],rel)
    history.append(dict(event=r['lesson_id'],tick=tick,key=key,ctx=ctx,source=source,raw=d['raw_sha256'],x=x.copy()));history[:]=history[-32:]
    req(r['history_counts']['committed']==len(history)and not r['history_counts']['pending']and r['history_counts']['seen']==stats['ONSET'],'actual committed causal inventory')
def audit(path):
    src=textwrap.dedent(inspect.getsource(base.audit))
    changes=(
        ("mode=start['regime'];seed=start['seed'];req(mode in ('stock','protect','dose')and seed in (2963,2971),'fixed prospective arm')","arm=start['regime'];mode='protect';seed=start['seed'];req(arm in ('stock_direction','contrast','sham','same_context')and seed in (3163,3167),'fixed prospective history arm')"),
        ("bank={};stats=Counter();drift=[];ratios=[];reconstruction=[]","bank={};history=[];stats=Counter();drift=[];ratios=[];reconstruction=[]"),
        ("for r in st(rows,'margin_guard'):","for r in (v for v in rows if v['stage'] in ('margin_guard','history_credit')):"),
        ("req(k in writer_score and r['mode']==mode,'actual teacher position')","req(k in writer_score and r['mode']==(arm if pos==0 else mode),'actual teacher position')"),
        ("req(np.array_equal(x,z) and not r['records'],'ONSET exactly stock')","history_check(r,x,z,e,source,decl,history,stats,arm)"),
        ("regime=mode,initial_anchor=","regime=arm,initial_anchor="))
    for a,b in changes:req(src.count(a)==1,'exact completed Y08 audit seam');src=src.replace(a,b)
    ns=dict(vars(base),history_check=history_check);exec(compile(src,'<exact Y08 audit with independent causal eligibility>', 'exec'),ns)
    result=ns['audit'](path)
    if result['status']=='INDEPENDENT_Y08_A72_AUDIT_PASS':result['status']='INDEPENDENT_Y20_HISTORY_AUDIT_PASS'
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=audit(a.raw)
    with a.out.open('x')as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
    print(result['status'],result.get('seed'),result.get('regime'),result.get('panels'),result.get('stats'))
if __name__=='__main__':main()
