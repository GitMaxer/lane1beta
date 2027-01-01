"""Independent Y15 pair credit audit using exact completed Y08 raw verifier."""
import argparse,hashlib,importlib.util,inspect,json,textwrap
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[1]/'y08'/'audit.py'
PIN='b3a0bf9ab913651d253b20ea7d444386fe31e38e0a6dddaed715524de969b4a3'
if hashlib.sha256(P.read_bytes()).hexdigest()!=PIN:raise RuntimeError('exact completed Y08 independent audit required')
spec=importlib.util.spec_from_file_location('y08_pair_independent_reference',P);base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
req,sha=base.req,base.sha
def source_parts(s):
    t=s.split('-');req(len(t)==5 and t[0]=='train'and t[1]in ('0','1')and t[2]in ('0','1','2','3')and t[3]in ('giver','receiver')and t[4]in ('0','1'),'fixed source pair')
    return t[1],(t[2],t[3])
def audit_pair(r,x,z,e,bank,source,stats,pair_mode):
    req(r['stage']=='pair_credit'and r['mode']==pair_mode,'actual pair ONSET receipt')
    ctx,key=source_parts(source);prev=[(k,v)for k,v in bank.items()if source_parts(k)[1]==key and source_parts(k)[0]!=ctx and v[1]!=r['target']]
    records=r['records'];req(len(records)==len(prev),'exact actual same cue opposite context prior bank')
    A=[];b=[];e=e.numpy().astype(np.float64);errors=[]
    for rec,(k,(p,target))in zip(records,prev):
        req(rec['source']==k and rec['target']==target and rec['feature_sha']==sha(p.tobytes()),'exact prior feature/target receipt')
        m=rec['before'];floor=min(max(m,0.),.05);row=r['gain']*(e[target]-e[r['target']])*p.astype(np.float64)
        req(rec['eligible']==(m>0.) and rec['floor']==floor,'positive competing margin only')
        native_m=m+row@x.astype(np.float64);pred=m+row@z.astype(np.float64)
        req(abs(native_m-rec['native'])<=2e-7 and abs(pred-rec['predicted'])<=2e-7 and abs(pred-rec['after'])<=3e-5*max(1.,abs(pred)),'actual competing margin arithmetic')
        if m>0.:
            A.append(row);b.append(floor-m);stats['pair_positive']+=1
            stats['pair_native_threat']+=int(native_m<floor-1e-6);stats['pair_actual_floor_loss']+=int(rec['after']<floor-1e-6)
            if pair_mode=='pair_protect':req(rec['after']>=floor-3e-5,'rounded competing floor')
        else:stats['pair_nonpositive_unconstrained']+=1
        errors.append(abs(pred-rec['after']))
    candidate=base.independent(x,A,b);ratio=float(np.linalg.norm(candidate.astype(np.float64))/np.linalg.norm(x.astype(np.float64)))
    req(abs(r['math']['ratio']-ratio)<=3e-6,'candidate budget independent')
    expected=x if pair_mode=='pair_stock'else candidate if pair_mode=='pair_protect'else x*ratio
    err=float(np.max(np.abs(expected-z)));req(err<=3e-6*max(1.,np.linalg.norm(x)),'exact independent paired direction')
    stats['pair_eligible_updates']+=int(bool(A));stats['pair_ratio_sum']+=ratio
    stats['pair_max_direction_error']=max(stats['pair_max_direction_error'],err)
    stats['pair_max_prediction_error']=max(stats['pair_max_prediction_error'],max(errors,default=0.))
def audit(path):
    src=textwrap.dedent(inspect.getsource(base.audit))
    changes=(
        ("mode=start['regime'];seed=start['seed'];req(mode in ('stock','protect','dose')and seed in (2963,2971),'fixed prospective arm')","pair_mode=start['regime'];mode='protect';seed=start['seed'];req(pair_mode in ('pair_stock','pair_protect','pair_dose')and seed in (3083,3091),'fixed prospective pair arm')"),
        ("for r in st(rows,'margin_guard'):","for r in (v for v in rows if v['stage'] in ('margin_guard','pair_credit')):"),
        ("req(k in writer_score and r['mode']==mode,'actual teacher position')","req(k in writer_score and r['mode']==(pair_mode if pos==0 else mode),'actual teacher position')"),
        ("req(np.array_equal(x,z) and not r['records'],'ONSET exactly stock')","_audit_pair(r,x,z,e,bank,source,stats,pair_mode)"),
        ("regime=mode,initial_anchor=","regime=pair_mode,initial_anchor="))
    for a,b in changes:req(src.count(a)==1,'exact completed Y08 independent audit seam');src=src.replace(a,b)
    ns=dict(vars(base),_audit_pair=audit_pair)
    exec(compile(src,'<exact Y08 audit with independent selective pair credit>', 'exec'),ns)
    result=ns['audit'](path)
    if result['status']=='INDEPENDENT_Y08_A72_AUDIT_PASS':result['status']='INDEPENDENT_Y15_PAIR_AUDIT_PASS'
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=audit(a.raw)
    with a.out.open('x')as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps({k:v for k,v in result.items()if k not in ('terminal','stage_counts')},sort_keys=True))
if __name__=='__main__':main()
