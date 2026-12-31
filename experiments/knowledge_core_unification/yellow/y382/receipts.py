"""Pure receipt and matched-lane diagnostics; no native authority or runtime imports."""
from hashlib import sha256
from pathlib import Path
import base64
import json
import numpy as np
from ..y381.receipt import unpack as _unpack32
from ..y276.bank import canonical

MODES=('stock','keyed','shuffled','zero')
STATES=('initial_unshifted','trained_calibrated')
KINDS=('basal','voltage','threshold','refractory','spikes')
SEEDS=(24801,24803,24807)

def need(ok,msg):
    if not ok:raise ValueError(msg)

def pinned_document(path,manifest):
    """Independent expected archive pin supplied by the checked branch manifest."""
    path=Path(path);size=path.stat().st_size
    candidates=[r for r in manifest if r['local_raw_bytes']==size]
    need(bool(candidates) and size<=32*1024*1024,'historical raw archive size')
    raw=path.read_bytes();pin=sha256(raw).hexdigest()
    rows=[r for r in candidates if len(raw)==size and r['local_raw_sha256']==pin]
    need(len(rows)==1,'historical raw archive mismatch')
    doc=json.loads(raw);seed=doc['capture']['manifest']['seed']
    need(type(seed) is int and seed in SEEDS and rows[0]['seed']==seed,'unexpected owner')
    return doc

def unpack(o):
    """Historical archive f64 operator/chart alongside exact typed f32/i32 lanes."""
    if o.get('dtype')!='<f8':return _unpack32(o)
    shape=o['shape'];need(type(shape) is list and 1<=len(shape)<=2 and all(type(n) is int and 1<=n<=256 for n in shape),'archive f64 shape')
    size=8*int(np.prod(shape));encoded=o['base64']
    need(type(encoded) is str and len(encoded)==((size+2)//3)*4,'archive f64 size')
    b=base64.b64decode(encoded,validate=True)
    need(len(b)==size and sha256(b).hexdigest()==o['sha256'],'archive f64 checksum')
    out=np.frombuffer(b,dtype='<f8').reshape(shape).copy();need(np.isfinite(out).all(),'finite archive f64')
    return out

def address(key,salt=None):
    b=sha256(b'Y313-address-v1\0'+canonical([tuple(key),salt])).digest()
    return (2*np.unpackbits(np.frombuffer(b,dtype='u1'),bitorder='little')[:64].astype(float)-1)/8.

def interact(x,z,g=.35):
    # Independent reproduction of the matched-norm input oracle; no runtime.
    norm=lambda v: v/max(np.linalg.norm(v),1e-12)
    u=norm(x);v=z-float(z@u)*u
    if np.linalg.norm(v)<=1e-12:raise ValueError('collinear memory code')
    return (np.sqrt(1-g*g)*u+g*norm(v))*np.linalg.norm(x)

def typed(o,dtype,shape):
    need(type(o) is dict and o.get('dtype')==dtype,'physical lane dtype')
    x=unpack(o)
    need(x.shape==shape and np.isfinite(x).all(),'finite shaped physical lane')
    return x

def frame(z,*,full):
    need(type(z) is dict and type(z['tick']) is int and z['tick']>=0,'exact physical clock')
    raw=typed(z['raw'],'<f4',(128,));src=typed(z['sources'],'<i4',(128,))
    need(np.isin(src,(-2,-1,0,1)).all() and np.array_equal(raw==0,src==-1),'source/activity parity')
    n=z['current_events']
    need(type(n) is int and 0<=n<=128 and n==np.count_nonzero(src>=0),'current source event count')
    active=z['active']
    need(type(active) is list and all(type(i) is int and i in (0,1) for i in active) and len(set(active))==len(active),'physical active zones')
    need(type(z['lanes']) is dict and set(z['lanes'])== (set(KINDS) if full else {'basal','spikes'}),'exact captured lanes')
    lanes={k:typed(v,'<f4',(2,128)) for k,v in z['lanes'].items()}
    need(np.isin(lanes['spikes'],(0.,1.)).all(),'typed emitted spikes')
    need(all(np.all(v[[i for i in (0,1) if i not in active]]==0) for v in lanes.values()),'inactive lane must be zero')
    if 'refractory' in lanes:need(np.min(lanes['refractory'])>=0,'nonnegative refractory')
    return raw,src,lanes

def validate_rows(r,*,count=8,start=None,full=False):
    """Verify all true physical frames, not only the first scored event."""
    rows=r['rows'];need(type(rows) is list and len(rows)==count,'complete physical frame schedule')
    first=None
    for i,z in enumerate(rows):
        frame(z,full=full)
        if start is not None:need(z['tick']==start+i+1,'physical clock differs from frozen snapshot')
        elif i:need(z['tick']==rows[i-1]['tick']+1,'noncontiguous physical clock')
        if first is None and z['current_events']>0:first=i
    recorded=r['first']
    need((recorded is None or type(recorded) is int) and recorded==first,'exact first current event')
    return None if first is None else rows[first]

def _literal(r):
    ids=r['ids'];need(type(ids) is list and 1<=len(ids)<=4096 and all(type(i) is int and 0<=i<=50256 for i in ids),'BPE token receipt')
    need(type(r['cue']) is str,'literal cue receipt')
    cue=typed(r['cue_input'],'<f4',(64,));typed(r['input'],'<f4',(64,))
    need(type(r['resolved']) is dict and set(r['resolved'])=={'key','proof','pins'},'resolved source receipt')
    return ids,r['cue'],r['cue_input']['sha256'],r['resolved']

def validate_held(rows,subjects,clock):
    """Enforce the complete predeclared matched factorial and exact paired snapshots.

    Clock equality is auditable from raw rows. Exact native owner/RNG equality
    still needs independently captured restore receipts, not an asserted flag.
    """
    need(type(clock) is int and clock>=0 and len(subjects)==len(set(subjects))==4,'fixed source cohort')
    expected={(ss,s,ctx,mode) for ss in STATES for s in subjects for ctx in ('A','D','E') for mode in MODES}
    need(type(rows) is list and len(rows)==len(expected),'complete held attempts')
    table={}
    for r in rows:
        k=tuple(r[i] for i in ('snapshot','source','context','mode'))
        need(k in expected and k not in table,'undeclared or duplicate held arm')
        _literal(r);validate_rows(r,start=clock if k[0]==STATES[0] else clock+768,full=True)
        for field in ('configured_mass','delivered_mass'):
            x=r[field];need(type(x) in (float,int) and np.isfinite(x) and x>=0,'finite delivered dose')
        table[k]=r
    need(set(table)==expected,'incomplete held factorial')
    for ss in STATES:
        for s in subjects:
            for ctx in ('A','D','E'):
                group=[table[ss,s,ctx,mode] for mode in MODES]
                need(all(_literal(v)==_literal(group[0]) for v in group),'matched arms changed cue or route receipt')
                need(group[1]['configured_mass']==group[2]['configured_mass'],'matched configured dose')
        keyed=sum(table[ss,s,ctx,'keyed']['delivered_mass'] for s in subjects for ctx in ('A','D','E'))
        sham=sum(table[ss,s,ctx,'shuffled']['delivered_mass'] for s in subjects for ctx in ('A','D','E'))
        need(abs(keyed-sham)<=1e-8,'matched total delivered dose per snapshot')
    return table

def validate_experiment(c):
    """Validate complete timing of calibration, acquisition and matched probe arms."""
    m=c['manifest'];clock=m['clock']
    need(type(clock) is list and len(clock)==2 and all(type(v) is int and v>=0 for v in clock),'native start clock')
    G=m['groups'];subjects=m['subjects'];anchors=m['anchors'];arm=c['arms']['factor']
    need(len(subjects)==16 and len(set(subjects))==16 and len(anchors)==4 and len(set(anchors))==4 and not(set(subjects)&set(anchors)),'fixed disjoint fixture')
    need(G['paired']==subjects[:8] and G['held']==subjects[8:] and arm['probe_subjects']==G['held'][:4],'fixed source split')
    need(len(m['cal'])==4 and [r['source'] for r in m['cal']]==anchors,'complete held-out anchor panel')
    for r in m['cal']:validate_rows(r,count=4,start=clock[1],full=True)
    need(set(arm['other'])=={'B','C','D','E'} and len(arm['trainA'])==32,'complete acquisition manifest')
    start=clock[1]
    for ctx,rr,wanted in [('A',arm['trainA'],subjects)]+[(k,arm['other'][k],G['paired']) for k in ('B','C','D','E')]:
        need(len(rr)==2*len(wanted) and [r['source'] for r in rr]==[s for s in wanted for _ in range(2)] and all(r['context']==ctx for r in rr),'fixed acquisition order')
        for r in rr:
            validate_rows(r,start=start,full=False);start+=8
    need(start==clock[1]+768 and len(arm['route_controls'])==48 and c['physical_ticks']==1552,'exact experiment denominator')
    return validate_held(arm['read'],arm['probe_subjects'],clock[1])

def _relative(a,b):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    return float(np.linalg.norm(a-b)/max(float(np.linalg.norm(a)),float(np.linalg.norm(b)),1e-12))

def attenuation_pair(keyed,shuffled):
    """Describe every matched tick, including silent ones; not causal attribution.

    Pre-reset voltage minus effective threshold is a comparator proxy, not a
    substitute for the actual emitted spike or metabolic/refractory gate.
    """
    validate_rows(keyed,full=True);validate_rows(shuffled,full=True)
    out=[]
    for a,b in zip(keyed['rows'],shuffled['rows'],strict=True):
        need(a['tick']==b['tick'],'mismatched physical comparison clock')
        ar,asrc,al=frame(a,full=True);br,bsrc,bl=frame(b,full=True)
        activea=np.array([i in a['active'] for i in (0,1)])[:,None];activeb=np.array([i in b['active'] for i in (0,1)])[:,None]
        both=activea&activeb;elig_a=(al['refractory']<=0)&activea;elig_b=(bl['refractory']<=0)&activeb
        gap_a=(al['voltage'].astype(float)-al['threshold'].astype(float))*activea;gap_b=(bl['voltage'].astype(float)-bl['threshold'].astype(float))*activeb
        ca=(gap_a>=0)&elig_a;cb=(gap_b>=0)&elig_b
        out.append(dict(tick=a['tick'],common_active_cells=int(both.sum()*128),
            basal_relative=_relative(al['basal'],bl['basal']),
            comparator_gap_common_relative=None if not both.any() else _relative(gap_a[np.broadcast_to(both,gap_a.shape)],gap_b[np.broadcast_to(both,gap_b.shape)]),
            eligibility_disagreement=int(np.count_nonzero(elig_a!=elig_b)),
            comparator_proxy_disagreement=int(np.count_nonzero(ca!=cb)),
            spike_disagreement=int(np.count_nonzero(al['spikes']!=bl['spikes'])),
            current_mesh_relative=_relative(ar*(asrc>=0),br*(bsrc>=0)),
            mesh_source_disagreement=int(np.count_nonzero(asrc!=bsrc)),
            current_counts=(a['current_events'],b['current_events'])))
    return tuple(out)

def attenuation_summary(table,subjects):
    out={}
    for ss in STATES:
        pairs=[(table[ss,s,c,'keyed'],table[ss,s,c,'shuffled']) for s in subjects for c in ('A','D','E')]
        rows=[z for a,b in pairs for z in attenuation_pair(a,b)]
        keys=('basal_relative','comparator_gap_common_relative','eligibility_disagreement','comparator_proxy_disagreement','spike_disagreement','current_mesh_relative','mesh_source_disagreement')
        def stats(k):
            vv=[r[k] for r in rows if r[k] is not None]
            return dict(observed=len(vv),mean=float(np.mean(vv)) if vv else None)
        out[ss]=dict(paired_attempts=len(pairs),matched_ticks=len(rows),same_event_count_ticks=sum(z['current_counts'][0]==z['current_counts'][1] for z in rows),
            max_paired_delivered_mass_delta=max(abs(a['delivered_mass']-b['delivered_mass']) for a,b in pairs),lanes={k:stats(k) for k in keys})
    return dict(snapshots=out,runtime_authority=False,scope='descriptive matched physical lanes; no transfer or causal proof')
