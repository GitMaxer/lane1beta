"""Recompute native filler×template rectangles, never assume a checkerboard task."""
import argparse,base64,hashlib,json,math,struct
from pathlib import Path
from contrast import rectangle,tensor,require

ARMS=('stock','key_only','source_cue','common_cue_sham')
def sha(b):return hashlib.sha256(b).hexdigest()
def one(items,msg):
    require(len(items)==1,msg);return items[0]
def first(items,msg):
    require(bool(items),msg);return items[0]
def score(r):
    b=base64.b64decode(r['score_f32_b64'],validate=True)
    require(sha(b)==r['score_f32_sha256'] and len(b)==50257*4,'full score bytes')
    x=struct.unpack('<50257f',b);require(all(map(math.isfinite,x)),'finite scores')
    if r['eventful']: require(max(range(len(x)),key=x.__getitem__)==r['winner'],'argmax')
    return x
def audit(path,manifest):
    raw=Path(path).read_bytes();m=json.loads(Path(manifest).read_text())
    require(len(raw)==m['raw_bytes'] and sha(raw)==m['raw_sha256'] and raw.endswith(b'\n'),'pinned raw bytes')
    a=[json.loads(l)for l in raw.splitlines()];require(len(a)==m['raw_lines'],'line count')
    s=a[0];end=a[-1]
    require(s['stage']=='start' and s['seed']==m['seed'] and s['runtime']==m['source_runtime'] and tuple(s['arms'])==ARMS,'start pin')
    require(end['stage']=='terminal' and end['status']=='COMPLETE' and end['same_owner'],'native completion')
    cases={r['key']:r for r in s['cases']};out=[]
    for arm in ARMS:
        rr=[r for r in a if r.get('arm')==arm and r.get('stage')=='panel' and r.get('tag')=='post']
        panels={r['key']:r for r in rr};require(len(rr)==len(panels)==8,'complete panel')
        require(len({(r['owner_after'],r['W_after'],r['sidecar_after']) for r in rr})==1,'same owner/W/sidecar')
        # Rows = literal template; cols = observed color. Both templates ask color (same role).
        keys=[f'A-{f}-{t}' for t in (0,2) for f in (0,1)]
        group=rr[0]['owner_after']+':'+rr[0]['W_after']+':'+arm
        rivals=[cases[k]['response_ids'][0] for k in keys[:2]]
        require(len(set(rivals))==2,'distinct target pair')
        seam={k:[] for k in ('raw_query','ca3_pole','presented','read')}
        for i,k in enumerate(keys):
            c,p=cases[k],panels[k]
            require(c['variant']==[0,0,2,2][i] and c['word'] in ('tan','red') and c['response_ids']==[rivals[i%2]],'frozen filler/template design')
            h=one([z for z in p['geometry']if z['stage']=='hmce_begin'],'source receipt')
            require(h['source']==k and h['raw_sha']==sha(c['prompt'].encode()) and h['prompt_ids']==c['prompt_ids'],'literal source join')
            require(p['expected']==[rivals[i%2],50256],'expected content+EOS')
            z=one([z for z in p['ranks'] if z['position']==0],'first scores')
            require(z['target']==rivals[i%2],'rank target join')
            v=score(z);rv=[v[j]for j in rivals]
            q=first([e for e in p['events']if e['stage']=='raw_query'],'raw query')
            ca=first([e for e in p['events']if e['stage']=='ca3_cleanup'],'cleanup')
            d=[e for e in p['events']if e['stage']=='decoder_component' and e['pos']==0]
            require(len(d)==1,'first read receipt')
            require(d[0]['prefix']==z['prefix']==[],'first native decoder/score position join')
            for name,rec in (('raw_query',q['vector']),('ca3_pole',ca['pole']),('presented',d[0]['presented']),('read',d[0]['read'])):
                seam[name].append(dict(cell=[i//2,i%2],group=group+':'+name,source=h['raw_sha'],x=tensor(rec),eventful=(z['eventful'] if name in ('presented','read') else True),target=z['target'],rival_scores=rv if name=='read' and z['eventful'] else None))
        for name,cells in seam.items():
            res=rectangle(cells,factor_names=['literal_template','visible_color'],rivals=rivals)
            require(not res['checkerboard_rivals'] and res['affine_bound'] is None,'invalid checkerboard admission')
            out.append(dict(seed=s['seed'],arm=arm,seam=name,**res))
    return dict(seed=s['seed'],raw_sha=m['raw_sha256'],scope='archive native nuisance rectangle, not checkerboard role×filler, no causal readout identification',results=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw_dir',type=Path);p.add_argument('--out',required=True,type=Path);x=p.parse_args()
    o=[audit(x.raw_dir/f'{s}.raw.jsonl',x.raw_dir/f'{s}.manifest.json')for s in (4013,4019,4027)]
    x.out.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
