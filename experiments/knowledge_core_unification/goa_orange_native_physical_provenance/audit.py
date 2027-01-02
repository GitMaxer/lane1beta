"""N14 read-only physical provenance consistency, not factual authority.

Stock observe mode intentionally uses dose=0: a recorded scheduled lane is
not a causal afferent modification. Event.source describes planned input;
actual row.record identifies the scheduled lane. Never mint a receipt/route
from hash equality or from a detached Event. Caller-serialized cooperative
in-process diagnostic. Native learning and graph search remain untouched.
"""
from dataclasses import dataclass,field
from collections import Counter
import numpy as np
from ziwago.memory.native_knowledge_core import ROLES,digest
from ziwago.memory.native_knowledge_port import Session,lanes
from ziwago.memory.native_knowledge_coordinates import CoordinateView


def require(ok,message):
    if not ok:raise ValueError(message)


def frame_index(raw):
    out={}
    for r in raw:
        k=(r['position'],r['tick']);require(k not in out,'ambiguous independent raw frame')
        out[k]=r
    return out


def frame_check(row,raw):
    require(raw['tags']is not None and row['tick']==raw['tick']and row['active']==raw['active'],'raw frame missing/final source mismatch')
    require(row['spikes']==digest(raw['spikes'])and row['mesh']==digest(raw['mesh'])and row['final_source']==digest(raw['tags']),'raw frame hash mismatch')


def _indexes(windows,raw):
    ix=frame_index(raw);joins={};deliveries=[]
    for w in windows:
        frames={}
        for f in w['frames']:
            require(f['tick']not in frames,'ambiguous window frame');r=ix.get((w['position'],f['tick']));require(r is not None,'missing independent raw frame');frame_check(f,r);frames[f['tick']]=r
        for d in w['deliveries']:
            require(d['dose']==0 and d['base']==d['afferent'],'only exact stock observe zero dose supported')
            require(w['start']<d['tick']<=w['start']+w['ticks'] and d['zone']in w['active'],'delivery outside actual window/ZAP scope')
            deliveries.append((w,d));k=(d['tick'],d['zone']);r=frames.get(d['tick'])
            if r is not None and d['zone']in r['active']:
                require(k not in joins,'ambiguous actual delivery/frame join');joins[k]=(w,d,r)
    return deliveries,joins


@dataclass(frozen=True)
class PhysicalObservation:
    event_key:str
    tick:int
    zone:int
    planned_input_sha:str
    event_read_record:str
    observed_lane_record:str
    observed_lane_kind:str
    observed_lane_tile:int
    observed_lane_sha:str
    observed_page_sha:str|None
    observed_page_revision:int|None
    observed_page_event:str|None
    observed_page_carrier:str|None
    event_spikes:int
    event_mesh_tags:int
    stock_eligible:bool
    classification:str
    source_lane_consistent:bool
    same_carrier_page_lane:bool
    dose:float=0.
    semantic_witness:bool=field(default=False,init=False)
    joined_authority:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)


def audit_session(session,raw_frames):
    """Audit actual closed full-page observe Session, before any bank commit.

    Source lane and recalled page lanes independently reconstructed using
    exact current immutable bank pages, stock compose and lanes. Raw frame
    tensor hashes AND independent per-zone scalar counts verify stock events.
    A later actual Page.event can be compared against the observed candidate;
    no alternative candidate is substituted, no acquisition API is called.
    """
    require(type(session)is Session and session._closed and session.mode=='observe'and not session.ambiguous,'closed unambiguous full-page observe session required')
    b=session.core;source=session.source;before=b.fingerprint();pages={p.key:p for p in b.pages}
    require('source'not in pages and 'source_only'not in pages,'reserved source record collides with native Page key')
    require(b.revision==session.core_revision and before==session.core_before,'session bank no longer current')
    payload,_=b.compose(source);expected={('source',l.kind,l.index):digest(l.values)for l in lanes(b.layout,payload,'source',1.)}
    for p in pages.values():expected.update({(p.key,l.kind,l.index):digest(l.values)for l in lanes(b.layout,p.payload,p.key,1.)})
    deliveries,joins=_indexes(session.windows,raw_frames)
    for w,d in deliveries:
        require(not w.get('role_addressed'),'full-page observer required')
        require(d['geometry']==expected.get((d['record'],d['kind'],d['tile'])),'stock lane geometry/identity mismatch')
        # Stock recalled-page lane belongs to a page in that same zone and
        # listed actual per-window resonance; source fallback distinct.
        if d['record']!='source':
            p=pages[d['record']];require(p.zone==d['zone'] and any(x['record']==p.key and x['zone']==d['zone']for x in w['resonances']),'page not in actual zone resonance list')
        else:
            require(not any(x['zone']==d['zone']and x['record']in pages and pages[x['record']].code.fingerprint==source.fingerprint for x in w['resonances']),'source fallback suppressed by same-carrier recalled page')
    result=[]
    for a,e in session.events:
        require(a.issuer is b._issuer and a.revision==b.revision and a.source==source.fingerprint==e.source and e.read_record=='observed_source','stock planned-event/source semantics mismatch')
        w,d,raw=joins.get((e.tick,e.zone),(None,None,None));require(raw is not None,'event lacks independent frame join')
        require(a.zones==tuple(w['active'])and a.weights==tuple(w['weights'])and a.energy==tuple(w['energy']),'stock activation differs from actual window')
        n=int(np.count_nonzero(raw['spikes'][e.zone]));m=int(np.count_nonzero(raw['tags']==e.zone))
        require(n==e.spikes and m==e.mesh_tags and e.local_delivery,'independent event-count/local observation mismatch')
        p=pages.get(d['record']);matches=d['record']=='source';same=p is not None and p.code.fingerprint==source.fingerprint
        eligible=bool(n and m and e.local_delivery and e.energy>=b.min_energy and e.zone in a.zones and a.energy[e.zone]>=b.min_energy and e.tick>int(b._last_event_tick[e.zone]))
        status='input_source_lane_observed'if matches else 'same_carrier_existing_page_lane_observed'if same else 'different_carrier_existing_page_lane_observed'
        result.append(PhysicalObservation(e.key,e.tick,e.zone,e.source,e.read_record,d['record'],d['kind'],d['tile'],d['geometry'],p.fingerprint if p else None,p.revision if p else None,p.event if p else None,p.code.fingerprint if p else None,n,m,eligible,status,matches,same))
    require(len({x.event_key for x in result})==len(result),'duplicate stock Event identity')
    # Compare stock selection ordering, not a proposed improved scheduler.
    # The stock Session.learn_observed eligible filter is slightly weaker
    # than NativeKnowledgeCore._admit on activation-energy; use its own rule.
    old_order=[(a,e)for a,e in session.events if e.spikes and e.mesh_tags and e.local_delivery and e.energy>=b.min_energy and e.zone in a.zones and e.read_record in('source',source.fingerprint,'observed_source')]
    selected=max(old_order,key=lambda v:(v[1].tick,v[1].mesh_tags,-v[1].zone))[1].key if old_order else None
    eligible=[x for x in result if x.stock_eligible]
    require(b.fingerprint()==before,'audit changed current native bank')
    return dict(observations=tuple(result),selected_event=selected,actual_source_eligible=sum(x.source_lane_consistent for x in eligible),eligible=len(eligible),same_page_eligible=sum(x.same_carrier_page_lane for x in eligible),classification_counts=dict(Counter(x.classification for x in result)),delivery_rows=len(deliveries),frame_joins=len(joins),event_joins=len(result),execution_permitted=False,semantic_witness=False,joined_authority=False)


def audit_role_windows(view,lease,windows,raw_frames):
    """RoleSession publicly returns windows only, *not* acquired Events.

    Verify actual per-role page+geometry+zone and raw frame on the exact live
    lease. A mixed-role lease never becomes a single source/event receipt.
    """
    require(isinstance(view,CoordinateView),'current native coordinate view required');h=view.validate(lease);b=view._bank;before=b.fingerprint()
    pages={p.key:p for p in b.pages};refs=tuple(lease.addresses);require(tuple(r.role for r in refs)==ROLES,'canonical roles required')
    expected={}
    for i,r in enumerate(refs):
        p=pages[r.key];v=np.zeros(64,dtype=np.float32);v[b.layout.slices[i]]=p.code.fields[i]
        expected[(r.key,r.role,0)]=(digest(v),p.zone,r)
    deliveries,joins=_indexes(windows,raw_frames);rows=[]
    for w,d in deliveries:
        require(w.get('role_addressed')and w.get('acquired')and w['activation_source']==h.fingerprint,'actual stock role-session source mismatch')
        hit=expected.get((d['record'],d['kind'],d['tile']));require(hit is not None and hit[:2]==(d['geometry'],d['zone']),'actual role lane differs from its address')
        require(any((x['record'],x['role'],x['zone'],x['geometry'])==(d['record'],d['kind'],d['zone'],d['geometry'])for x in w['resonances']),'actual role lane not in rendered role plan')
        _,_,raw=joins.get((d['tick'],d['zone']),(None,None,None));r=hit[2];n=int(np.count_nonzero(raw['spikes'][d['zone']]))if raw is not None else None;m=int(np.count_nonzero(raw['tags']==d['zone']))if raw is not None else None
        rows.append(dict(tick=d['tick'],zone=d['zone'],role=r.role,page_key=r.key,page_sha=r.page_sha,page_event=r.event,field_sha=r.field_sha,geometry=d['geometry'],frame_join=raw is not None,spikes=n,mesh_tags=m,dose=0.))
    view.validate(lease);require(b.fingerprint()==before,'role audit changed bank')
    return dict(status='frame_only_no_exported_event_authority',planned_carrier=h.fingerprint,rows=rows,mixed_pages=len({r.key for r in refs})>1,event_authority=False,execution_permitted=False,semantic_witness=False,joined_authority=False)
