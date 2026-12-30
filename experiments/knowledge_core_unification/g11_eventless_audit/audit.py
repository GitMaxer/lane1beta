"""Read-only historical G11 audit. No owner, model, or policy import."""
import argparse, base64, collections, hashlib, json, math
from pathlib import Path
import numpy as np
PINS={4013:'4cb1e33ed41aadd8de60d481f996e5f0b992cfddc28feb974877a9bddfdbad98',4019:'1c662c13c7d0508c88ee6309fe25db5f9a35bb23e763f9bad44471112e2062a6'}
ARMS=('stock','key_only','source_cue','common_cue_sham')
def require(c,m):
    if not c: raise ValueError(m)
def sha(b): return hashlib.sha256(b).hexdigest()
def arr(p,shape,dtype='float32'):
    require(p['shape']==list(shape) and p['dtype']==dtype,'tensor geometry')
    b=base64.b64decode(p['b64'],validate=True)
    require(sha(b)==p['sha256'],'raw SHA')
    x=np.frombuffer(b,dtype={'float32':'<f4','int64':'<i8'}[dtype])
    require(x.size==math.prod(shape) and np.isfinite(x).all(),'raw geometry/finite')
    return x.reshape(shape)
def frame(f):
    z=arr(f['spikes'],(4,1,256)); fi=arr(f['final'],(1,256),'int64'); wi=arr(f['winner'],(1,256),'int64')
    w=arr(f['weights'],(4,)); m=arr(f['mesh'],(1,256)); q=arr(f['input'],(64,)); r=arr(f['router'],(1,64))
    require(f['tick']==f['before']+1 and np.all(z>=0),'clock/spikes')
    require(set(np.flatnonzero(w))==set(f['active']) and np.all(w>=0) and abs(w.sum()-1)<2e-6,'gate')
    require(np.all(z[[i for i in range(4) if i not in f['active']]]==0),'inactive spike')
    require(np.isin(fi,[-2,-1,0,1,2,3]).all() and np.isin(wi,[-1,0,1,2,3]).all(),'source labels')
    return dict(tick=f['tick'],prep=f['prep'],position=f['position'],active=f['active'],weights=w.tolist(),spikes=z.sum(axis=(1,2)).tolist(),
        zonal_winners=int((wi>=0).sum()),final_zonal=int((fi>=0).sum()),final_recurrent=int((fi==-2).sum()),final_empty=int((fi==-1).sum()),
        mesh_l2=float(np.linalg.norm(m)),input_sha=f['input']['sha256'],input_l2=float(np.linalg.norm(q)),router_sha=f['router']['sha256'],router_l2=float(np.linalg.norm(r)))
def summarize(fs):
    return dict(ticks=len(fs),spikes=float(sum(sum(f['spikes'])for f in fs)),winners=sum(f['zonal_winners']for f in fs),final_zonal=sum(f['final_zonal']for f in fs),final_recurrent=sum(f['final_recurrent']for f in fs),final_empty=sum(f['final_empty']for f in fs),max_mesh_l2=max((f['mesh_l2']for f in fs),default=None))
def only(xs,msg):
    require(len(xs)==1,msg);return xs[0]
def panel(x):
    ev=x['events']; fs=[frame(f) for f in ev if f['stage']=='physical']; a=x['actual']
    require(len(fs)==a['physical_ticks'] and [f['tick']for f in fs]==list(range(fs[0]['tick'],fs[0]['tick']+len(fs))),'physical count/continuity')
    sel=only([e for e in ev if e['stage']=='selected_query'],'selected q'); q=arr(sel['q'],(64,))
    gg=x['geometry']; ap=[e for e in gg if e['stage']=='actual_apical_context']; trans=[e for e in gg if e['stage']=='source_transport']
    prep=[f for f in fs if f['prep']]; positions=[]
    for rc in x['receipts']:
        p=rc['position']; d=[f for f in fs if not f['prep'] and f['position']==p]
        require([f['tick'] for f in d]==rc['physical_frame_ticks'],'decoder frames')
        windows=[]
        for w in rc['windows']:
            sub=[f for f in d if f['tick']in w['frame_ticks']]
            require([f['tick']for f in sub]==w['frame_ticks'] and len(sub)==w['actual_ticks'],'physical window')
            z=summarize(sub);require((z['final_zonal']>0)==w['final_zonal_event'],'final source event');windows.append(z)
        require(sum(w['ticks']for w in windows)==len(d) and any(w['final_zonal']>0 for w in windows)==rc['eventful'],'receipt availability')
        rk=only([r for r in x['ranks']if r['position']==p],'rank')
        require(rk['eventful']==rc['eventful'] and rk['full_vocabulary_count']==50257,'score receipt')
        sc=base64.b64decode(rk['score_f32_b64'],validate=True);require(len(sc)==4*50257 and sha(sc)==rk['score_f32_sha256'],'full score SHA')
        scores=np.frombuffer(sc,dtype='<f4');require(np.isfinite(scores).all(),'finite full score')
        comp=only([e for e in ev if e['stage']=='decoder_component'and e['pos']==p],'decoder component')
        rd=arr(comp['read'],(516,));present=arr(comp['presented'],(64,));require(all(f['input_sha']==comp['presented']['sha256']for f in d),'actual presented input')
        status='AVAILABLE' if rc['eventful'] else 'NO_FINAL_ZONAL_EVENT'
        require(rc['eventful'] or rk['rank'] is None,'eventless rank should not be evaluated')
        positions.append(dict(position=p,status=status,rank=rk['rank'],margin=rk['margin'],target_eos_margin=rk['target_eos_margin'],score_sha=rk['score_f32_sha256'],score_l2=float(np.linalg.norm(scores)),read_l2=float(np.linalg.norm(rd)),read_sha=comp['read']['sha256'],input_sha=comp['presented']['sha256'],windows=windows,physical=summarize(d)))
    return dict(key=x['key'],split=x['split'],arm=x['arm'],tag=x['tag'],owner=x['owner_after'],W=x['W_after'],exact=x['exact'],finish=a['finish_reason'],learned_eos=a['learned_eos'],selected=sel['indices'],resonances=sel['resonances'],q_sha=sel['q']['sha256'],q_norm=float(np.linalg.norm(q)),apical=[{k:e.get(k)for k in ('row','reason','status')}for e in ap],transport=[{k:e.get(k)for k in ('mode','status','angle')}for e in trans],prep=summarize(prep),positions=positions,frames=fs)
def load(path,seed):
    h=hashlib.sha256(); panels=[]; trainings=[]; terminals=[]; start=None; terminal=None
    with path.open('rb') as f:
        for line in f:
            require(line.endswith(b'\n'),'complete record');h.update(line);x=json.loads(line)
            if x['stage']=='start': require(start is None and x['seed']==seed,'source seed');start=x
            elif x['stage']=='panel' and x['tag']=='post': panels.append(panel(x))
            elif x['stage']=='training': trainings.append({k:x[k]for k in ('arm','wave','physical_ticks','scored','expected_positions','eventless')})
            elif x['stage']=='arm_terminal': terminals.append({k:x[k]for k in ('arm','owner','status','rows','total_W_path','trace_statuses')})
            elif x['stage']=='terminal':terminal=x
    require(h.hexdigest()==PINS[seed] and terminal['status']=='COMPLETE' and not terminal['release_permitted'],'exact completed no-release archive')
    require(len(panels)==32 and len({(p['arm'],p['key'])for p in panels})==32,'fixed 4x8 post inventory')
    require(len({p['key']for p in panels})==8 and {p['arm']for p in panels}==set(ARMS),'arm inventory')
    return dict(raw_sha256=h.hexdigest(),terminal={k:terminal[k]for k in ('status','actual_W_path_matched','same_owner','release_permitted')},panels=panels,trainings=trainings,arm_terminal=terminals)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw_dir',type=Path);a=p.parse_args()
    print(json.dumps({s:load(a.raw_dir/f'{s}.jsonl',s)for s in PINS},sort_keys=True,allow_nan=False))
