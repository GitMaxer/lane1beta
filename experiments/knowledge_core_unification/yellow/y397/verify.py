"""Pure external-pinned exact schedule verifier for native bridge stages."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from ..y382.receipts import need,typed,frame,validate_rows
STAGES={
 'y384':((24901,24903,24907),1808,('A','D','E'),'tonic_'),
 'y387':((25001,25003,25007),1808,('A','D','E'),'swap_'),
 'y391':((25101,25103,25107),1296,('A',),'ref_'),
 'y395':((25201,25203),1296,('A',),'cal_')}
def pinned(path,manifest,stage):
    p=Path(path);size=p.stat().st_size
    need(size<=40*1024*1024,'bounded receipt')
    rows=[r for r in manifest if type(r['local_raw_bytes']) is int and r['local_raw_bytes']==size]
    need(bool(rows),'external byte length');raw=p.read_bytes();sha=hashlib.sha256(raw).hexdigest()
    pin=[r for r in rows if r['local_raw_sha256']==sha];need(len(pin)==1,'external raw pin')
    doc=json.loads(raw);seed=doc['capture']['manifest']['seed']
    need(type(seed) is int and seed in STAGES[stage][0] and pin[0]['seed']==seed,'fixed owner pin')
    return doc,sha
def full_row(r,start,local_required):
    rows=r['rows'];need(type(rows) is list and len(rows)==8,'exact eight physical ticks');first=None;mass=0.;nlocal=0
    for i,z in enumerate(rows):
        need(type(z['tick']) is int and z['tick']==start+i+1,'exact matched clock')
        lanes=z['lanes'];need(set(lanes)=={'voltage','threshold','refractory','spikes','basal','v_d','v_a','tonic'},'complete full native lanes')
        _,src,base=frame(dict(z,lanes={k:lanes[k] for k in ('voltage','threshold','refractory','spikes','basal')}),full=True)
        for k in ('v_d','v_a','tonic'):
            v=typed(lanes[k],'<f4',(2,128));need(all(np.all(v[j]==0) for j in (0,1) if j not in z['active']),'inactive extended lane')
            if k=='tonic':
                need(np.all((v>=0)&(v<=6)) and np.array_equal(v*256,np.rint(v*256)),'bounded lattice current')
                need(all(float(v[j].astype(float).sum())==192. for j in z['active']),'exact local current mass');mass+=float(v.astype(float).sum())
        if z['current_events']>0 and first is None:first=i
        rec=z.get('local_receipts',{})
        need(type(rec) is dict and set(rec)==({str(j) for j in z['active']} if local_required else set()),'complete local receipt keys')
        nlocal+=len(rec)
    need(r['first']==first and (first is None or type(r['first']) is int),'first current observation')
    return mass,nlocal
def _count(v):
    return type(v) is int and 0<=v<=128

def strict_local(z,zone,stage,expected=None):
    """Independent per-cell replay, separate from the historical keys-only check.

    Compare real emitted identities, not merely equal count. A refusal remains a
    refusal; this function never performs a local clone, native step or write.
    """
    rec=z['local_receipts'][str(zone)]
    need(type(rec) is dict and type(rec.get('admitted')) is bool,'typed local admission')
    tonic32=typed(z['lanes']['tonic'],'<f4',(2,128))[zone];tonic=tonic32.astype(float)
    observed=typed(z['lanes']['spikes'],'<f4',(2,128))[zone]>0
    if stage in ('y391','y395'):
        need(_count(expected) and _count(rec.get('target')) and rec['target']==expected,'independently derived target count')
    if not rec['admitted']:
        need(type(rec.get('reason')) is str and bool(rec['reason']) and np.all(tonic==1.5),'uniform refused fallback')
        return False
    gap32=typed(rec['gap'],'<f4',(128,));slope32=typed(rec['slope'],'<f4',(128,));gap=gap32.astype(float);slope=slope32.astype(float)
    e=typed(rec['eligible'],'<i4',(128,));sp=typed(rec['baseline_spikes'],'<i4',(128,))
    need(np.all(slope>0) and np.isin(e,(0,1)).all() and np.isin(sp,(0,1)).all(),'typed exact comparator support')
    e=e.astype(bool);sp=sp.astype(bool)
    need(np.array_equal(sp,e&(gap>0)) and _count(rec.get('base_count')) and rec['base_count']==int(sp.sum()),'same-state baseline mask')
    pred=gap+slope*(tonic-1.5);mask=e&(pred>0)
    # Reproduce the actual FP32 local instrumentation arithmetic, rather
    # than widening the declared margin bound to cover FP64 subtraction.
    actual32=typed(z['lanes']['voltage'],'<f4',(2,128))[zone]-typed(z['lanes']['threshold'],'<f4',(2,128))[zone]
    pred32=gap32+slope32*(tonic32-np.float32(1.5))
    recorded=rec.get('max_margin_error');err=float(np.max(abs(actual32-pred32)))
    need(type(recorded) in (float,int) and np.isfinite(recorded) and 0<=recorded<=2e-5 and abs(err-recorded)<=1e-8 and err<=2e-5,'finite local margin replay')
    need(_count(rec.get('predicted_count')) and rec['predicted_count']==int(mask.sum()) and _count(rec.get('actual_count')) and rec['actual_count']==int(observed.sum()),'complete local counts')
    # Crucial: same count does not establish a correct event identity.
    need(np.array_equal(mask,observed),'local predicted and emitted spike masks differ')
    if stage=='y387':
        need(int(mask.sum())==int(sp.sum()),'same-state exact count')
    else:
        need(type(rec.get('admitted_mask')) is bool,'typed reference admission')
        if rec['admitted_mask']:
            need(int(mask.sum())==expected and np.all(abs(pred[e])>2e-4-1e-8),'guarded reference count')
        else:need(np.all(tonic==1.5),'uniform unqualified fallback')
    return True

def _spike_schedule(r):
    return np.array([[int(typed(z['lanes']['spikes'],'<f4',(2,128))[i].sum()) for i in range(2)] for z in r['rows']],dtype=int)

def strict_table(table,stage,prefix,subjects,archive):
    """Re-derive target schedules; Y395 uses only the other three prototypes."""
    if stage=='y384':return dict(checked=0,admitted=0,refused=0,source_disjoint_schedules=0)
    budgets={}
    if stage=='y395':
        from ..y395.profile import conservative
        prototypes={s:_spike_schedule(table['prototype',s,'A','keyed']) for s in subjects}
        budgets={s:conservative(np.stack([v for k,v in prototypes.items() if k!=s])) for s in subjects}
        need(archive['budgets']=={k:v.tolist() for k,v in budgets.items()},'fit-only source-disjoint calibrated schedule differs')
    checked=admitted=0
    for (kind,s,ctx,mode),r in table.items():
        if not mode.startswith(prefix):continue
        target=budgets[s] if stage=='y395' else _spike_schedule(table[kind,s,ctx,'keyed']) if stage=='y391' else None
        for ti,z in enumerate(r['rows']):
            for i in z['active']:
                admitted+=int(strict_local(z,i,stage,None if target is None else int(target[ti,i])));checked+=1
    return dict(checked=checked,admitted=admitted,refused=checked-admitted,source_disjoint_schedules=len(budgets))

def verify(d,stage,sha,*,replay_local=False):
    seeds,ticks,ctxs,prefix=STAGES[stage];c=d['capture'];m=c['manifest'];ar=c['arms']['factor'];G=m['groups'];subjects=m['subjects'];anchors=m['anchors'];clock=m['clock']
    need(type(clock) is list and len(clock)==2 and all(type(v) is int and v>=0 for v in clock),'start clock');start=clock[1]
    need(c['physical_ticks']==ticks and c['rollback_exact'] is True and c['no_native_training'] is True,'tick count and declared scope')
    need(len(subjects)==len(set(subjects))==16 and len(anchors)==len(set(anchors))==4 and not(set(subjects)&set(anchors)),'fixed disjoint fixture')
    need(G['paired']==subjects[:8] and G['held']==subjects[8:] and ar['probe_subjects']==G['held'][:4],'fixed source split')
    need([r['source'] for r in m['cal']]==anchors,'fixed anchor order')
    for r in m['cal']:
        need(len(r['rows'])==4,'anchor window')
        # Full extended lanes are captured even for anchor panel. Validate
        # exactly the native base frame and extra finite lane shape.
        for i,z in enumerate(r['rows']):
            need(type(z['tick']) is int and z['tick']==start+i+1,'anchor clock')
            frame(dict(z,lanes={k:z['lanes'][k] for k in ('voltage','threshold','refractory','spikes','basal')}),full=True)
    acq_clock=start
    need(set(ar['other'])=={'B','C','D','E'},'complete contexts')
    for ctx,rr,wanted in [('A',ar['trainA'],subjects)]+[(k,ar['other'][k],G['paired']) for k in ('B','C','D','E')]:
        need(len(rr)==2*len(wanted) and [r['source'] for r in rr]==[s for s in wanted for _ in range(2)] and all(r['context']==ctx for r in rr),'fixed acquisition')
        for r in rr:validate_rows(r,start=acq_clock,full=False);acq_clock+=8
    need(acq_clock==start+768 and len(ar['route_controls'])==48,'complete acquisition clock')
    modes=('stock','keyed','shuffled','zero',prefix+'keyed',prefix+'sham',prefix+'wrong',prefix+'zero')
    table={};mass=local=0;attempts=0
    for kind,rr,contexts in [('prototype',ar['prototypes'],('A',)),('held',ar['read'],ctxs)]:
        expected={(kind,s,ctx,mode) for s in ar['probe_subjects'] for ctx in contexts for mode in modes}
        need(len(rr)==len(expected),'complete matched factorial')
        for r in rr:
            k=(kind,r['source'],r['context'],r['mode']);need(k in expected and k not in table,'no duplicate or unregistered matched row')
            need(stage=='y384' or r['kind']==kind,'exact presentation kind')
            need(r['snapshot']=='trained_calibrated','frozen snapshot')
            ids=r['ids'];need(type(ids) is list and 1<=len(ids)<=4096 and all(type(i) is int and 0<=i<=50256 for i in ids),'typed BPE')
            typed(r['cue_input'],'<f4',(64,));typed(r['input'],'<f4',(64,))
            need(type(r['resolved']) is dict and set(r['resolved'])=={'key','proof','pins'},'literal route receipt')
            v,num=full_row(r,acq_clock,stage!='y384' and k[-1].startswith(prefix));mass+=v;local+=num;attempts+=1;table[k]=r
        for s in ar['probe_subjects']:
            for ctx in contexts:
                group=[table[kind,s,ctx,mode] for mode in modes];first=group[0]
                need(all(v['cue']==first['cue'] and v['ids']==first['ids'] and v['resolved']==first['resolved'] and v['cue_input']['sha256']==first['cue_input']['sha256'] for v in group),'matched cue/route/physical input witness')
    need(784+8*attempts==ticks,'exact physical tick denominator')
    result=dict(stage=stage,seed=m['seed'],sha256=sha,physical_ticks=ticks,matched_attempts=attempts,full_physical_frames=attempts*8,tonic_mass=mass,local_receipts=local)
    if replay_local:result['strict_local_replay']=strict_table(table,stage,prefix,ar['probe_subjects'],ar)
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=STAGES);p.add_argument('manifest',type=Path);p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--replay-local',action='store_true');a=p.parse_args()
    man=json.loads(a.manifest.read_text());result=[]
    for f in a.paths:
        d,sha=pinned(f,man,a.stage);result.append(verify(d,a.stage,sha,replay_local=a.replay_local))
    a.out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n');print(result)
if __name__=='__main__':main()
