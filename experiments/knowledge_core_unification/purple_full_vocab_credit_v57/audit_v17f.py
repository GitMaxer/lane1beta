"""Recompute actual teacher winner categories; not an update reconstruction."""
import argparse,collections,gzip,hashlib,json
from pathlib import Path
RAW='685f9089409339fc0450bad766438380dd8ae7940dd399c349852065c314fde0'
EOS=50256
def require(ok,msg):
    if not ok:raise ValueError(msg)
def audit(path):
    h=hashlib.sha256();n=0;pairs={};writers={};phys={}
    with gzip.open(path,'rb')as f:
        for l in f:
            n+=1;h.update(l);r=json.loads(l)
            if r['stage']=='native_pair_credit':
                for a in r['actual']:
                    k=(r['lesson_id'],a['target_position']);require(k not in pairs,'duplicate pair credit');pairs[k]=a
            elif r['stage']=='writer':
                a=r['receipt'];k=(r['lesson_id'],a['position']);require(k not in writers,'duplicate writer');writers[k]=a
            elif r['stage']=='v17_token_physical':
                k=(r['lesson'],r['position']);require(k not in phys,'duplicate physical');phys[k]=r
    require(h.hexdigest()==RAW and n==6873,'pinned actual raw')
    require(pairs.keys()==writers.keys()==phys.keys() and len(pairs)==576,'teacher/writer/physical complete join')
    groups=collections.defaultdict(collections.Counter);pathnorm=collections.defaultdict(float)
    for k,a in pairs.items():
        w=writers[k];p=phys[k];pos=k[1];t=a['target_token_id'];event=a['loss_status']=='scored'
        require(t==w['teacher_target'] and pos==p['position'] and a['prefix_ids']==p['prefix'],'actual target/position/prefix')
        require(event==w['scored']==a['mesh_event_available']==p['eventful'],'actual score/event agreement')
        require((pos==1)==(t==EOS),'content/STOP known')
        stage='A'if 'g12-A-' in k[0]else 'B'if 'g12-B-' in k[0]else None
        require(stage is not None,'cohort');group=stage+('_ONSET'if pos==0 else '_STOP')
        win=a['predicted_before_update']
        cat='unavailable'if not event else 'correct'if t==win else 'wrong_EOS'if win==EOS else 'wrong_other'
        groups[group][cat]+=1;pathnorm[group]+=w['w_applied']
        require(event or w['w_applied']==0,'eventless W update')
    return {'raw_sha':RAW,'lines':n,'joined_positions':len(pairs),'categories':groups,'actual_W_path':pathnorm,
            'identifiability':'teacher winner ID, status and W path scalar only; no actual teacher read vector, full logits, W before/after bytes or same-rival alternatives; cannot reconstruct CE direction or compare candidate on this owner'}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    a.out.write_text(json.dumps(audit(a.raw),indent=2,sort_keys=True)+'\n')
