"""Fresh detached online source lifecycle, exact preservation, bounded allocation."""
import argparse,gzip,json
from pathlib import Path
from collections import Counter
import numpy as np
from lifecycle_v8 import *

def relation_key(src):
    f=parse(src.raw)
    return (f.situation.text(src.raw),tuple((p.identity.text(src.raw),p.measurement.text(src.raw),p.kind.text(src.raw),p.texture.text(src.raw))for p in f.participants))

def held_relations(model,route,law,labels,masses,*,interpolation=False):
    chart=next(c for k,c in model.active.items()if k[0]==route)
    rows=model._rows(chart.windows)
    fit=[r for r in rows if r.context==route and r.split=='fit']
    groups=sorted({r.group for r in fit})[:2]
    require(len(groups)==2,'independent live source families')
    refs=[[int(s[1:])for s in group]for group in groups]
    pairs=((refs[0][0],refs[1][0]),(refs[0][1],refs[1][1]))
    out=[]
    states=[]
    if interpolation:
        for a,t in product(range(2),repeat=2):
            k=a if law=='direct'else 1-a
            states.append(((masses[2*a]+masses[2*a+1])//2,labels[k],('smooth','rough')[t]))
    else:
        for a,sub,t in product(range(2),repeat=3):
            k=a if law=='direct'else 1-a
            states.append((masses[2*a+sub],labels[k],('smooth','rough')[t]))
    for pair in pairs:
        for i,st in enumerate(states):
            for ori,query in product(range(2),repeat=2):
                out.append(make_source(pair,route,(st,states[(i+1)%len(states)]),ori,query,1,'observed',-1))
    seen={relation_key(s)for s,v in model.live.values()}
    require(not any(relation_key(s)in seen for s in out),'held genuinely new ordered relation')
    return tuple(out)

def world(seed,offset,order,masses):
    m=LifecycleV8(Config(enabled=True,seed=seed,max_slots=6,max_active_coefficients=35,max_total_coefficients=56))
    stages=[];retained=0;anchors_exact=0;slots_exact=0;source_count=0;held_records=[];held_before={}
    def append(w,laws,*,routes=None,directions=DIRECTIONS,labels=('metal','wood'),mr=masses,changes=()):
        nonlocal retained,anchors_exact,slots_exact,source_count
        old={k:c.digest for k,c in m.active.items()};anchors=dict(m.anchors);slots=dict(m.slots)
        rows=law_sources(w,laws,offset=offset,labels=labels,masses=mr,random_seed=seed);source_count+=len(rows)
        s=m.append_window(rows,w,routes=routes,directions=directions)
        for k,d in old.items():
            if k[0]in changes:continue
            require(k in m.active and m.active[k].digest==d,'unrelated chart changed')
            retained+=1
        require(all(m.anchors[k]==v for k,v in anchors.items()),'stable anchor changed');anchors_exact+=len(anchors)
        require(all(m.slots[k]==v for k,v in slots.items()),'slot index changed');slots_exact+=len(slots)
        stages.append(dict(window=w,source_rows=len(rows),laws=laws,directions=directions,selected_routes=routes,
            active_coefficients=s['active_coefficients'],allocated_coefficients=s['allocated_coefficients'],slots=s['slot_count'],anchors=s['anchor_count'],
            payload_bytes=s['serialized_logical_payload_bytes'],archive_count=s['archive_count'],model_sha=s['model_sha'],
            active_hashes=s['active'],events=[x for x in s['events']if x['window']==w]))
    for w in (0,1):append(w,{'Dawn':'direct','Night':'reverse'},directions=(order[0],))
    for w in (2,3):append(w,{'Dawn':'direct','Night':'reverse'},directions=(order[1],))
    require(m._active_coeff()==14,'both directional acquisitions')
    def inspect(route,law,labels,mr,tag):
        rows=held_relations(m,route,law,labels,mr);interp=held_relations(m,route,law,labels,mr,interpolation=True)
        keys=[k for k in m.active if k[0]==route]
        ev=m.evaluate_detached(rows,keys=keys);iv=m.evaluate_detached(interp,keys=keys)
        q=np.random.default_rng(np.random.SeedSequence([seed,888])).normal(size=64).astype(np.float32)
        receipts=[]
        for src in (*rows,*interp):
            r=m.sidecar(src.raw,q);require(r.vector_bytes==q.tobytes(),'sidecar query changed')
            receipts.append(dict(source=src.source_id,raw=src.prompt,raw_sha=src.digest,relation_sha=sha(canon(relation_key(src))),receipt=r.digest,payload=r.payload))
        held_records.append(dict(tag=tag,route=route,law=law,held_new_ordered_relation_rows=len(rows),held_interpolation_rows=len(interp),evaluation=ev,interpolation=iv,receipts=receipts))
        return rows,interp,ev,iv
    for route,law in [('Dawn','direct'),('Night','reverse')]:
        held_before[route]=inspect(route,law,('metal','wood'),masses,'initial')
    dm=(1,3,7,9)if masses!=(1,3,7,9)else(3,5,11,13)
    for w in (4,5):append(w,{'Dusk':'reverse','Anchor':'direct'},routes=('Dusk',),mr=dm)
    require(m._active_coeff()==21,'new context expanded exact sparse maps')
    inspect('Dusk','reverse',('metal','wood'),dm,'new_context')
    for w in (6,7):append(w,{'Mist':'direct','Storm':'reverse'},labels=('stone','cloth'),mr=masses)
    require(m._active_coeff()==35 and len(m.slots)==6,'new slots and routes')
    for route,law in [('Mist','direct'),('Storm','reverse')]:inspect(route,law,('stone','cloth'),masses,'new_slots')
    # Old held relations exactly same map/evaluation after unrelated expansion.
    for route,(rows,interp,ev,iv)in held_before.items():
        keys=[k for k in m.active if k[0]==route]
        require(m.evaluate_detached(rows,keys=keys)==ev and m.evaluate_detached(interp,keys=keys)==iv,'old held evaluation drift')
    for w in (8,9):append(w,{'Fog':'reverse','Anchor':'direct'},routes=('Fog',),mr=dm)
    require(m._active_coeff()==35 and all(k[0]!='Fog'for k in m.active),'capacity refusal')
    before_revision={k:c.digest for k,c in m.active.items()}
    append(10,{'Dawn':'reverse','Anchor':'direct'},routes=('Dawn',))
    require({k:c.digest for k,c in m.active.items()}==before_revision,'premature revision')
    append(11,{'Dawn':'reverse','Anchor':'direct'},routes=('Dawn',),changes=('Dawn',))
    require(all(c.version==2 for k,c in m.active.items()if k[0]=='Dawn'),'qualified revision')
    require(m._active_coeff()==35 and m._allocated()==42,'archive accounting')
    inspect('Dawn','reverse',('metal','wood'),masses,'qualified_revision_new_law')
    oldrows,oldinterp,oldev,oldiv=held_before['Dawn']
    changed=m.evaluate_detached(oldrows,keys=[k for k in m.active if k[0]=='Dawn'])
    held_records.append(dict(tag='intentional_old_law_after_revision',route='Dawn',prior=oldev,after=changed,
        limitation='old source law conflicts with newly qualified law; old chart archived exact, not simultaneous old-law behavior retention'))
    for w in (12,13):append(w,{'Null':'random','Anchor':'direct'},routes=('Null',))
    require(all(k[0]!='Null'for k in m.active),'random law false admission')
    for w in (14,15):append(w,{'Foil':'direct','Veil':'reverse'},labels=('glass','paper'))
    require(len(m.slots)==6 and all(k[0]not in ('Foil','Veil')for k in m.active),'slot capacity')
    # Old exact source map authority; reversible revocation restores evidence not chart activation.
    old={k:c for k,c in m.active.items()};anchor=dict(m.anchors);slot=dict(m.slots)
    victim=next(c for k,c in old.items()if k[0]=='Night'and k[2]==order[0])
    sid,rev,_=victim.support[0];affected={k for k,c in old.items()if any(s==sid and v==rev for s,v,h in c.support)}
    before=m.summary();m.revoke(sid,rev);after=m.summary();m.restore(sid,rev);restored=m.summary()
    require(set(m.active)==set(old)-affected,'revocation affected incorrect chart')
    require(all(m.active[k].digest==old[k].digest for k in m.active),'unrelated revocation changed chart')
    require(m.live[sid][0].revision==rev+1 and not m.live[sid][1],'restore must not recreate authority')
    revocation=dict(source=sid,revision=rev,affected=[str(k)for k in sorted(affected)],before=before['active_coefficients'],after=after['active_coefficients'],restored=restored['active_coefficients'])
    old={k:c for k,c in m.active.items()};victim=next(c for k,c in old.items()if k[0]=='Mist')
    sid,rev,_=victim.support[0];raw=m.live[sid][0].raw;f=parse(raw);s=f.participants[0].measurement;modified=raw[:s.start]+b'10'+raw[s.end:]
    affected2={k for k,c in old.items()if any(z==sid and v==rev for z,v,h in c.support)}
    m.correct(sid,rev,modified);require(set(m.active)==set(old)-affected2,'revision affected incorrect chart')
    require(all(m.active[k].digest==old[k].digest for k in m.active),'unrelated correction changed chart')
    require(m.anchors==anchor and m.slots==slot,'anchor or slot overwritten')
    correction=dict(source=sid,revision=rev,affected=[str(k)for k in sorted(affected2)],active_coefficients=m._active_coeff())
    snap=m.snapshot();require(m.verify_snapshot(snap),'snapshot verification');summary=m.summary()
    compact_held=[]
    for h in held_records:compact_held.append({k:v for k,v in h.items()if k!='receipts'})
    out=dict(seed=seed,offset=offset,order=order,source_rows=source_count,stages=stages,
             exact_retained_old_chart_checks=retained,exact_retained_anchor_checks=anchors_exact,exact_retained_slot_checks=slots_exact,
             old_held_evaluation_after_expansion_exact=True,slot_count=len(m.slots),final=summary,
             revocation=revocation,correction=correction,snapshot_sha=snap['sha256'],snapshot_verified=True,held=compact_held)
    return out,dict(summary=out,snapshot=snap,held=held_records)

def controls():
    out=[]
    for i,seed in enumerate((3907,3911,3923)):
        m=LifecycleV8(Config(enabled=True,seed=seed))
        for w in (0,1):m.append_window(law_sources(w,{'Random':'random','Anchor':'direct'},offset=500+100*i,random_seed=seed),w,routes=('Random',))
        out.append(dict(seed=seed,law='random',active=len(m.active),reports=m.reports,snapshot_sha=m.snapshot()['sha256']))
    m=LifecycleV8(Config(enabled=True,seed=3931))
    for w in (0,1):m.append_window(law_sources(w,{'Dawn':'direct','Night':'direct'},offset=800),w)
    out.append(dict(seed=3931,law='global',active=len(m.active),reports=m.reports,snapshot_sha=m.snapshot()['sha256']))
    require(all(r['active']==0 for r in out),'false local controls')
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--full',type=Path,required=True);a=p.parse_args()
    worlds=[];full=[]
    for seed,offset,order,masses in ((3943,0,DIRECTIONS,(2,4,6,8)),(3947,300,DIRECTIONS[::-1],(1,3,7,9))):
        x,f=world(seed,offset,order,masses);worlds.append(x);full.append(f)
        print(seed,order,'source rows',x['source_rows'],'chart retention checks',x['exact_retained_old_chart_checks'],'anchors',x['exact_retained_anchor_checks'],
              'coeff final',x['final']['active_coefficients'],x['final']['allocated_coefficients'],'bytes',x['final']['serialized_logical_payload_bytes'],flush=True)
    cs=controls()
    print('random/global local maps',[x['active']for x in cs],flush=True)
    out=dict(scope='detached source-only lifecycle; no native owner, writes, reads, learning ticks, teacher',worlds=worlds,controls=cs)
    a.out.write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')
    a.full.write_bytes(gzip.compress(canon({'scope':out['scope'],'worlds':full,'controls':cs}),mtime=0))
