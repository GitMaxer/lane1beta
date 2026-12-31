"""Independent streaming audit of exact H6 and V4 raw receipts; detached."""
import argparse,collections,hashlib,json,math
from pathlib import Path
def need(ok,msg):
    if not ok:raise ValueError(msg)
def ref(k,rev=1):return hashlib.sha256(json.dumps([k,rev],separators=(',',':')).encode()).hexdigest()
def audit(path,kind):
    expected={'H6':('e5a9e43f3dfa3b395bb8ec78ec46eedd7e999d4613a565120415e8a5453e8ca5',384,15),'V4':('45ba20bf27861f1d87837d7bb19ac474cc8275672ddfdec78a648594061026e4',480,9)}[kind]
    h=hashlib.sha256();world={};panels={};n=collections.Counter();max_norm=0.;floor_violation=0;worst=0.;world_event={};last={};sum_norm=collections.defaultdict(float);consistent_a=0
    with path.open('rb') as f:
        for line in f:
            h.update(line);x=json.loads(line);n[x['kind']]+=1;k=(x['seed'],x['negative'])
            if x['kind']=='writer':
                ev=x['event'];need(ev==world_event.get(k,0),'event continuity');world_event[k]=ev+1
                need(x['source_ref']==ref(x['key']) and x['pos']==ev%2,'actual writer source/position')
                need(len(x['arms'])==expected[2] and len({tuple(a['arm'])for a in x['arms']})==expected[2],'distinct policy inventory')
                norms=[];ra=collections.defaultdict(set)
                for a in x['arms']:
                    rp=tuple(a['arm']);key=k+rp
                    need(key not in last or a['before_sha']==last[key],'native projector chain')
                    last[key]=a['after_sha'];norms.append(a['actual']);sum_norm[key]+=a['actual']
                    need(abs(a['actual']-x['budget'])<=2e-7+3e-6*x['budget'] and abs(a['actual']-a['writer_norm'])<=2e-7+3e-6*a['actual'],'actual represented norm')
                    if x['stage']=='A':ra[rp[0]].add(a['after_sha'])
                    if kind=='H6' and rp[1] in ('slab','comp') and a['floor_min_slack'] is not None:
                        worst=min(worst,a['floor_min_slack']);floor_violation+=a['floor_min_slack'] < -2e-6
                    if kind=='V4' and rp[1]=='protect' and a['old_min_delta'] is not None:
                        worst=min(worst,a['old_min_delta']);floor_violation+=a['old_min_delta'] < -2e-6
                if x['stage']=='A':need(all(len(q)==1 for q in ra.values()),'A policy same owner bytes');consistent_a+=1
                max_norm=max(max_norm,max(norms)-min(norms))
            elif x['kind']=='panel':
                key=k+tuple(x['arm'])+(x['stage'],x['cohort'])
                need(key not in panels,'unique panel')
                rows={}
                for a in x['rows']:
                    rk=tuple(a['key'])+(a['wrapper'],);need(rk not in rows,'unique cases')
                    xact=a['winner']==a['target'] and a['continuation']==6
                    need(a['exact']==xact and (a['winner']!=6 or a['continuation'] is None),'actual committed-onset+EOS')
                    sm=a['source_mode'];rkey=list(a['key'])
                    if sm=='swapped':rkey[2]=1-rkey[2]
                    need(a['source_ref']==ref(rkey,2 if sm=='stale' else 1),'source ref pin')
                    if sm!='current' or x['cohort'].startswith('unobserved'):need(not a['authorized'],'unqualified source')
                    rows[rk]=a
                panels[key]=rows
            else:need(False,'refusal or unknown record')
    need(h.hexdigest()==expected[0] and len(world_event)==8 and all(v==expected[1]for v in world_event.values()) and not floor_violation,'exact raw/complete native writer/floor')
    ag={};per=[]
    pairs=sorted({key[:4] for key in panels})
    for key in pairs:
        a=panels[key+('A','old_clean')];b=panels[key+('B','old_clean')];new=panels[key+('B','new_clean')]
        need(set(a)==set(b),'same old held endpoint')
        A={k for k,v in a.items()if v['exact'] and v['authorized']};B={k for k,v in b.items()if v['exact'] and v['authorized']}
        ax=panels[key+('A','old_drift')];bx=panels[key+('B','old_drift')];X={k for k,v in ax.items()if v['exact'] and v['authorized']};Y={k for k,v in bx.items()if v['exact'] and v['authorized']}
        row=dict(seed=key[0],negative=key[1],route=key[2],policy=key[3],A=len(A),B=len(B),retained=len(A&B),lost=len(A-B),newly_correct_old=len(B-A),new_exact=sum(v['exact']and v['authorized']for v in new.values()),A_drift=len(X),B_drift=len(Y),retained_drift=len(X&Y),lost_drift=len(X-Y),newly_correct_drift=len(Y-X))
        per.append(row);ak=('random' if row['negative'] else 'structured')+'/'+key[2]+'/'+key[3]
        q=ag.setdefault(ak,collections.Counter())
        for z,v in row.items():
            if z not in ('seed','negative','route','policy'):q[z]+=v
    return dict(raw=h.hexdigest(),kind=kind,counts=n,world_count=len(world_event),A_policy_byte_equal_events=consistent_a,max_actual_norm_pair=max_norm,worst_floor=worst,aggregate=ag,per=per)
def main():
    p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--kind',choices=('H6','V4'),required=True);a=p.parse_args()
    print(json.dumps(audit(a.path,a.kind),sort_keys=True,allow_nan=False))
if __name__=='__main__':main()
