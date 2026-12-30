"""Independent exact observed native pos0 mixture/TTFS/physical chain audit.
No model owner, source authority, inference, training, restore, or default change.
Consumes already captured typed in-memory observer records and actual outer call
receipts. A caller declaration is never an authenticated source or permission.
"""
from dataclasses import dataclass
import base64,hashlib,math
from pathlib import Path
import torch
from torch.nn import functional as F
from ziwago.organism.trainer_handoff import data_sha256
FLAT_SHA='65a3d70f2b944a4e4b4f0421fe7eeb1f2cc2354c4b087f61d2ec62b12165dd30'
CODEC_SHA='9ff09f502e555c5cd8117fccaa45fda9d3a9b8becf254ef27e26d339766b478d'
HANDOFF_SHA='feb39e6d0ee32e9f0673c43e9325b209ab4a34b922a1ad6cdc76751f868dbc5d'
VEC=('q','syntax_context','syntax_drive','syntax_query','readout_context','episodic_context','tdr_context','apical_context','mesh_base_state','mesh_state')
BASE=('syntax_query','readout_context','episodic_context','tdr_context')
MAX_CELLS=65536

def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def is_sha(s):return type(s)is str and len(s)==64 and all(c in '0123456789abcdef'for c in s)
def is_id(s):return type(s)is str and 0<len(s)<=256 and '\x00'not in s
def is_int(x):return type(x)is int

def check_source(repo):
    for p,h in (('ziwago/organism/flat.py',FLAT_SHA),('ziwago/cortex/genesis_engine.py',CODEC_SHA),('ziwago/organism/trainer_handoff.py',HANDOFF_SHA)):
        require(sha((Path(repo)/p).read_bytes())==h,'exact current native math/typed digest source pin')

def bytes_of(t):return t.detach().contiguous().cpu().numpy().tobytes()
def pack(t,typed=True):
    require(type(t)is torch.Tensor and t.dtype==torch.float32 and t.device.type=='cpu'and 0<t.numel()<=MAX_CELLS and bool(torch.isfinite(t).all()),'bounded actual tensor')
    b=bytes_of(t);x=dict(shape=list(t.shape),dtype='float32',sha256=sha(b),b64=base64.b64encode(b).decode('ascii'))
    if typed:x['typed_sha256']=data_sha256(t)
    return x

def packet(x,shape=None,*,typed=True):
    keys={'shape','dtype','sha256','b64'}|({'typed_sha256'}if typed else set())
    require(type(x)is dict and set(x)==keys and x['dtype']=='float32' and type(x['shape'])is list and 1<=len(x['shape'])<=3 and all(is_int(d)and d>0 for d in x['shape']),'exact bounded FP32 packet schema')
    sh=tuple(x['shape']);n=math.prod(sh);require(1<=n<=MAX_CELLS and (shape is None or sh==shape),'actual tensor shape/size')
    require(type(x['b64'])is str and len(x['b64'])==4*((4*n+2)//3)and is_sha(x['sha256']),'bounded exact raw packet storage')
    try:b=base64.b64decode(x['b64'],validate=True)
    except (ValueError,TypeError)as e:raise ValueError('malformed actual packet bytes')from e
    require(len(b)==n*4 and sha(b)==x['sha256'],'exact observed raw packet digest')
    t=torch.frombuffer(bytearray(b),dtype=torch.float32).reshape(sh);require(bool(torch.isfinite(t).all()),'finite observed tensor')
    if typed:require(is_sha(x['typed_sha256'])and data_sha256(t)==x['typed_sha256'],'exact native typed packet digest')
    return t

def eq(a,b):return a.dtype==b.dtype and a.shape==b.shape and bytes_of(a)==bytes_of(b)
def cos(a,b):
    x,y=a.double().reshape(-1),b.double().reshape(-1);den=float(x.norm()*y.norm());return None if den==0 else max(-1.,min(1.,float((x@y)/den)))
def unit64(x):
    x=list(map(float,x));norm=math.sqrt(math.fsum(v*v for v in x));return [v/max(norm,1e-12)for v in x]
def arithmetic(row):
    require(type(row)is dict and row.get('stage')=='source_residual_transmission' and is_id(row.get('source_key'))and is_id(row.get('scope_id'))and is_sha(row.get('owner_anchor_claim')),'bounded actual observer row')
    require(row.get('source_current')=='UNASSESSED'and row.get('source_claim')is False and row.get('execution_permitted')is False,'observer must not claim source authority')
    require(is_int(row.get('position'))and row['position']==0 and is_int(row.get('prefix_count'))and row['prefix_count']==0 and all(is_int(row.get(k))for k in ('episode_base_tick','tick_before','tick_after'))and 0<=row['episode_base_tick']<=row['tick_before']==row['tick_after'],'actual pos0 no extra physical tick')
    t={k:packet(row.get(k),(64,))for k in VEC};require(row.get('q_typed_sha')==row['q']['typed_sha256'],'actual q typed digest join')
    expected_base=[k for k in BASE if k=='syntax_query'or float(t[k].norm())>0.]
    require(type(row.get('base_sources'))is list and row['base_sources']==expected_base,'actual exact ordered native source inventory')
    syntax=F.normalize(t['q']+t['syntax_drive'],dim=0);base=torch.stack([F.normalize(t[k],dim=0)for k in expected_base],dim=0).sum(dim=0);mesh=F.normalize(base+t['apical_context'],dim=0)
    require(eq(syntax,t['syntax_query'])and eq(base,t['mesh_base_state'])and eq(mesh,t['mesh_state']),'actual exact observed CPU FP32 mix law')
    # Independent double arithmetic uses actual admitted source list, never invents missing source.
    s64=unit64([float(x)+float(y)for x,y in zip(t['q'],t['syntax_drive'])]);bs=[unit64(t[k])for k in expected_base];b64=[math.fsum(a[i]for a in bs)for i in range(64)];z64=[v+float(x)for v,x in zip(b64,t['apical_context'])];m64=unit64(z64)
    err=lambda u,v:max(abs(a-float(b))for a,b in zip(u,v))
    # Expose conditioning, don't substitute FP64 output or call small residual proof of physics.
    d64=dict(syntax_max_abs=err(s64,t['syntax_query']),base_max_abs=err(b64,t['mesh_base_state']),mesh_max_abs=err(m64,t['mesh_state']),pre_normalization_norm=math.sqrt(math.fsum(x*x for x in z64)))
    # Direct apical evidence remains distinct from learned SWR score context.
    r=row.get('apical_resonance');match=row.get('apical_match_resonance');available=row.get('apical_cue_available');pole=row.get('apical_pole_idx');status=row.get('apical_trace_status');swr=row.get('apical_swr_status')
    require(type(r)in(float,int)and math.isfinite(r)and 0<=r<=1 and type(match)in(float,int)and math.isfinite(match)and type(available)is bool and(pole is None or (is_int(pole)and pole>=0))and is_id(status)and is_id(swr),'typed actual apical metadata')
    cue=packet(row['apical_cue'],(64,))if available else None
    if not available:
        require(row.get('apical_cue')is None and r==0 and bool((t['apical_context']==0).all()),'absent actual apical cue must not contribute')
        apical='NO_CUE'
    elif float(cue.norm())>0 and swr.startswith('trace_fallback_'):
        require(eq(F.normalize(cue,dim=0)*float(r),t['apical_context']),'actual direct fallback cue/resonance mix');apical='EXACT_OBSERVED_DIRECT_CUE'
    elif swr=='learned_swr_context':
        require(abs(float(t['apical_context'].norm())-float(r))<=2e-6,'observed learned SWR amplitude, no missing replay reconstruction');apical='LEARNED_SWR_CONTEXT_UNRECONSTRUCTED'
    else:
        require(r==0 and bool((t['apical_context']==0).all()),'inactive or degenerate apical cue');apical='INACTIVE_CUE'
    contributions={k:F.normalize(t[k],dim=0)for k in expected_base};contributions['apical_context']=t['apical_context'];sums=t['mesh_base_state']+t['apical_context'];mass={}
    for k,v in contributions.items():mass[k]=dict(raw_norm=float(t[k].double().norm()),mixed_norm=float(v.double().norm()),cos_to_actual_mesh=cos(v,t['mesh_state']),algebraic_without_cos=cos(F.normalize(sums-v,dim=0),t['mesh_state']))
    return dict(pos=0,source_key=row['source_key'],scope_id=row['scope_id'],owner_anchor_claim=row['owner_anchor_claim'],exact_fp32_mix=True,independent_fp64=d64,source_mass=mass,apical_route=apical,mesh_raw_sha=row['mesh_state']['sha256'],q_typed_sha=row['q_typed_sha'],source_current='UNASSESSED',source_claim=False,execution_permitted=False)

def codec_formula(row):
    mode=row.get('codec_mode');cfg=row.get('codec_config');require(type(cfg)is dict and set(cfg)=={'d_vec','n_gamma_slots','bins_per_gamma','theta_period_ms','value_scale','supplied_role'},'exact observed codec configuration')
    d,n,b,p,scale,role=(cfg[k]for k in ('d_vec','n_gamma_slots','bins_per_gamma','theta_period_ms','value_scale','supplied_role'))
    require(is_int(d)and d==64 and is_int(n)and 1<=n<=6 and is_int(b)and 3<=b<=512 and is_int(p)and p==n*b and p*d<=MAX_CELLS and type(scale)is float and math.isfinite(scale)and scale>0 and role=='GAMMA_0_AGENT','bounded actual codec geometry')
    v=packet(row['actual_role_vector'],(64,));mesh=packet(row['mesh_state'],(64,));out=packet(row['token_input'],(64,));require(eq(v,mesh),'actual untransported native mesh input, external mix not supported')
    if mode=='bypass':
        require(all(row.get(k)is None for k in ('encoded_raster','decoded_raster','decoded_role','encode_detail','decode_detail'))and eq(v,out),'actual exact bypass with no codec events');return dict(mode=mode,exact=True,event_count=0,input_output_cos=cos(v,out),raster_sha=None,token_sha=row['token_input']['sha256'])
    require(mode=='normal','only observed normal/bypass codec allowed')
    er=packet(row['encoded_raster'],(p,d));dr=packet(row['decoded_raster'],(p,d));rv=packet(row['decoded_role'],(d,));require(eq(er,dr),'actual normal encoded raster exactly delivered');require(bool(((er==0)|(er==1)).all()),'actual native binary raster')
    # Independent exact current codec arithmetic, no call into codec or owner.
    delay=torch.round((1-v.clamp(-scale,scale)/scale)*.5*(b-1)).long();expected=torch.zeros((p,d),dtype=torch.float32);expected[delay,torch.arange(d)]=1.
    require(eq(expected,er),'actual encoded raster disagrees with exact native TTFS law')
    events=dr[:b].ne(0);available=events.any(dim=0);dt=events.long().argmax(dim=0).float();expected_rv=torch.where(available,scale*(1-2*dt/(b-1)),torch.zeros_like(dt))
    require(eq(expected_rv,rv)and eq(F.normalize(rv,dim=0),out),'actual first-event decode and normalized token law')
    en=row.get('encode_detail');de=row.get('decode_detail');require(type(en)is dict and set(en)=={'supplied_event_count','clipped_components','window'}and type(de)is dict and set(de)=={'supplied_available','supplied_extra'},'actual codec detail inventory')
    require(all(is_int(en[k])for k in ('supplied_event_count','clipped_components'))and all(is_int(de[k])for k in ('supplied_available','supplied_extra'))and en['supplied_event_count']==int(er.count_nonzero())==d and en['clipped_components']==int((v.abs()>scale).sum())and en['window']==[0,b]and de['supplied_available']==int(available.sum())==d and de['supplied_extra']==int(events.sum())-d==0,'actual event/role/clipping receipt')
    return dict(mode=mode,exact=True,event_count=d,input_output_cos=cos(v,out),raster_sha=row['encoded_raster']['sha256'],token_sha=row['token_input']['sha256'])

def verify(row):return dict(mix=arithmetic(row),codec=codec_formula(row),source_current='UNASSESSED',execution_permitted=False)

def integer_packet(x):
    require(type(x)is dict and set(x)=={'shape','dtype','sha256','b64'}and x['dtype']=='int64'and type(x['shape'])is list and 1<=len(x['shape'])<=3 and all(is_int(d)and d>0 for d in x['shape']),'native physical final-source packet type')
    n=math.prod(x['shape']);require(1<=n<=MAX_CELLS and type(x['b64'])is str and len(x['b64'])==4*((8*n+2)//3)and is_sha(x['sha256']),'bounded final-source bytes');b=base64.b64decode(x['b64'],validate=True);require(len(b)==8*n and sha(b)==x['sha256'],'exact actual final-source raw SHA');return torch.frombuffer(bytearray(b),dtype=torch.int64).reshape(tuple(x['shape']))
def items(rows,stage):return [z for z in rows if type(z)is dict and z.get('stage')==stage]
def one(rows,stage):
    a=items(rows,stage);require(len(a)==1,'exact single actual '+stage);return a[0]
def join_call(row,panel,independent_authority=None):
    """Strict pos0 observer row + actual historical/native Blue outer-call records.
    Caller must supply the actual independently captured panel, not invented rows.
    Source handle is the exact observed selection plus outer call identity, not
    authentication: source_current remains UNASSESSED even for scoped evidence.
    """
    v=verify(row);require(type(panel)is dict and panel.get('key')==row['source_key']and panel.get('owner_after')==row['owner_anchor_claim'],'same actual outer source case/owner anchor claim')
    for k in ('events','scoped','ranks','receipts'):require(type(panel.get(k))is list and len(panel[k])<=512,'bounded actual outer call inventory')
    ev=panel['events'];sc=panel['scoped'];sel=one(ev,'selected_query');require(type(sel.get('poles'))is list and len(sel['poles'])==1,'one actual selected native pole')
    q=packet(sel['q'],(64,),typed=False);pole=packet(sel['poles'][0],(64,),typed=False)
    require(eq(q,packet(row['q'],(64,))),'actual selected query carries same observed q')
    ss=one(sc,'scoped_selected_row');auth=ss.get('authority');ri=ss.get('row');require(type(auth)is bool and ss.get('selected_sha')==data_sha256(pole),'actual selected pole/typed scoped receipt')
    require(type(sel.get('indices'))is list and type(ss.get('candidate_rows'))is list and all(is_int(x)and x>=0 for x in ss['candidate_rows']),'actual selected native index inventory')
    if auth:
        require(ss.get('source')==row['source_key']and is_int(ri)and ri>=0 and sel['indices']==[ri]and ri in ss['candidate_rows'],'actual source-selected row join')
    else:require(ri is None and not sel['indices']and ss.get('source')in(None,row['source_key']),'unqualified source must not gain selected row')
    # Existing independent runner's authentic eligibility checker is optional;
    # its caller-provided row is evidence, never authority created here.
    evidence='SCOPED_SELECTION_OBSERVATION_ONLY'
    if independent_authority is not None:
        z=independent_authority;require(type(z)is dict and z.get('stage')=='authority_check'and z.get('key')==row['source_key']and type(z.get('eligible'))is list and type(z.get('selected'))is list and z['selected']==([ri]if auth else [])and all(is_int(x)and x>=0 for x in z['eligible'])and (not auth or ri in z['eligible']),'actual independent eligibility evidence join');evidence='SCOPED_SELECTION_WITH_REPORTED_INDEPENDENT_ELIGIBILITY'
    aps=items(sc,'scoped_apical');apical='UNASSESSED_MISSING_SCOPED_APICAL_RECEIPT'
    if aps:
        # Stable scoped native controller emits actual scoped apical once per decoder position in order.
        require(len(aps)==len(panel['ranks'])and aps[0].get('source')in(None,row['source_key'])and aps[0].get('actual_syntax_query_sha')==row['syntax_query']['typed_sha256'],'actual pos0 scoped apical syntax receipt')
        a=aps[0];require(a.get('trace_status')==row['apical_trace_status']and a.get('row')==row['apical_pole_idx'],'actual scoped apical status/row')
        if a['trace_status']=='unique':
            require(auth and a['row']==ri,'actual apical current selected row');apical='SCOPED_APICAL_ROW_JOIN'
            if row['apical_cue_available']:
                require(row['apical_cue']['typed_sha256']==ss['selected_sha'],'actual pos0 cue is selected pole, not target')
                apical='SCOPED_POS0_SELECTED_POLE_CUE_JOIN'
        else:apical='SCOPED_APICAL_NO_UNIQUE_TRACE'
    phy=items(ev,'physical');require(phy and len(phy)==panel['actual']['physical_ticks']and len(phy)<=512 and all(is_int(z.get('tick'))and is_int(z.get('before'))and type(z.get('prep'))is bool and z['tick']==z['before']+1 for z in phy),'actual whole-call physical inventory')
    require(phy[0]['before']==row['episode_base_tick']and [z['tick']for z in phy]==list(range(row['episode_base_tick']+1,row['episode_base_tick']+1+len(phy))),'actual contiguous whole native clock')
    frames=[z for z in phy if not z['prep']and type(z.get('position'))is int and z['position']==0];require(frames and frames[0]['before']==row['tick_before'],'actual clock across pos0 transmit/physics')
    rr=[z for z in panel['receipts']if type(z.get('position'))is int and z['position']==0];rk=[z for z in panel['ranks']if type(z.get('position'))is int and z['position']==0]
    require(len(rr)==len(rk)==1 and rr[0]['prefix']==rk[0]['prefix']==[] and rr[0]['tick_before']==row['tick_before'] and [z['tick']for z in frames]==rr[0]['physical_frame_ticks']==list(range(row['tick_before']+1,rr[0]['tick_after']+1)),'actual pos0 decoder frame/prefix join')
    tok=packet(row['token_input'],(64,));cort=[];fin=[]
    for z in frames:
        require(eq(packet(z['input'],(64,),typed=False),tok),'actual per-tick physical input equals observed token packet')
        weights=packet(z['weights'],typed=False);spikes=packet(z['spikes'],typed=False);f=integer_packet(z['final']);active=z.get('active');require(weights.ndim==1 and spikes.ndim==3 and spikes.shape[0]==weights.numel()and tuple(f.shape)==tuple(spikes.shape[1:])and bool((weights>=0).all()and(spikes>=0).all())and type(active)is list and len(set(active))==len(active)and all(is_int(i)and 0<=i<len(weights)for i in active),'actual routed cortical/final source tensor inventory')
        mask=torch.zeros_like(weights,dtype=torch.bool);mask[active]=True;require(not bool(((weights>0)&~mask).any()),'positive weight outside actual active routes');require(bool(((f>=-2)&(f<len(weights))).all()),'actual final source IDs')
        cort.append(int(((spikes>0)&((weights>0)&mask).view(-1,1,1)).sum()));fin.append(int((f>=0).sum()))
    comps=[z for z in items(ev,'decoder_component')if type(z.get('pos'))is int and z['pos']==0];require(len(comps)==1 and comps[0]['prefix']==[]and comps[0]['tick']==rr[0]['tick_after'],'actual pos0 decoder component clock')
    c=comps[0];require(eq(packet(c['q'],(64,),typed=False),q)and eq(packet(c['presented'],(64,),typed=False),tok),'actual decoder q/presented proof')
    read=packet(c['read'],typed=False);rank=rk[0];require(rank.get('full_vocabulary_count')==50257 and rank.get('feature_sha256')==data_sha256(read)and is_sha(rank.get('score_f32_sha256'))and type(rank.get('eventful'))is bool and rr[0]['eventful']is rank['eventful'],'actual full-vocabulary/event/read digest join')
    score_status='OBSERVED_SCORE_SHA_ONLY'
    if 'score_f32_b64'in rank:
        raw64=rank['score_f32_b64'];require(type(raw64)is str and len(raw64)==4*((50257*4+2)//3),'bounded observed full score vector');raw=base64.b64decode(raw64,validate=True);require(len(raw)==50257*4 and sha(raw)==rank['score_f32_sha256'],'actual full score SHA');scores=torch.frombuffer(bytearray(raw),dtype=torch.float32);require(bool(torch.isfinite(scores).all())and (not rank['eventful']or int(scores.argmax())==rank.get('winner')),'actual native score/winner evidence');score_status='OBSERVED_FULL_SCORE_BYTES'
    return dict(**v,join=dict(source_key=row['source_key'],scope_id=row['scope_id'],source_scope_id_join='OUTER_CALL_DECLARATION_ONLY',source_current='UNASSESSED',source_evidence=evidence,selected_row=ri,selected_pole_typed_sha=ss['selected_sha'],selected_query_raw_sha=sel['q']['sha256'],q_is_selected_pole=eq(q,pole),apical=apical,physical_frames=[z['tick']for z in frames],actual_routed_spikes=cort,actual_final_zonal=fin,decoder_feature_sha=rank['feature_sha256'],score_sha=rank['score_f32_sha256'],score_status=score_status,eventful=rank['eventful'],execution_permitted=False))

def stage_comparison(a,b):
    """Exact stage equality report, no inferred role or source semantics."""
    va,vb=verify(a),verify(b)
    out={k:a[k]['sha256']==b[k]['sha256']for k in ('q','mesh_state','actual_role_vector','token_input')}
    out['encoded_raster']=None if a['encoded_raster']is None or b['encoded_raster']is None else a['encoded_raster']['sha256']==b['encoded_raster']['sha256']
    out['decoded_role']=None if a['decoded_role']is None or b['decoded_role']is None else a['decoded_role']['sha256']==b['decoded_role']['sha256']
    return dict(source_claim=False,equal=out,observed_ttfs_collision=(not out['actual_role_vector'] and out['encoded_raster']is True),input_cos=cos(packet(a['actual_role_vector'],(64,)),packet(b['actual_role_vector'],(64,))),token_cos=cos(packet(a['token_input'],(64,)),packet(b['token_input'],(64,))),execution_permitted=False)

def join_blue_panel(panel,independent_authority=None):
    """Current exact trainer stage0 embedded observer schema; no cross-call row swap."""
    require(type(panel)is dict and all(is_id(panel.get(k))for k in ('tag','mode','key')),'actual outer tag/mode/source')
    rows=panel.get('source_residual');require(type(rows)is list and len(rows)==1 and type(rows[0])is dict,'exact one embedded actual pos0 observer row')
    row=rows[0];require(row.get('scope_id')==panel['tag']+':'+panel['mode']+':'+panel['key'],'exact actual outer embedded scope declaration')
    out=join_call(row,panel,independent_authority);j=out['join']
    # Native RouteController off scope selects a single pole without post-pole
    # transform. Positive selected q must be exactly the actual issued pole.
    if j['selected_row'] is not None:require(j['q_is_selected_pole']and row['q_typed_sha']==j['selected_pole_typed_sha'],'actual source-qualified native selected q/pole identity')
    j['source_scope_id_join']='EXACT_EMBEDDED_OUTER_PANEL_DECLARATION';j['source_current']='UNASSESSED';return out

def join_blue_inventory(panels,independent_authorities=None):
    require(type(panels)is tuple and 1<=len(panels)<=1024,'bounded explicit observer panel inventory')
    if independent_authorities is None:independent_authorities=(None,)*len(panels)
    require(type(independent_authorities)is tuple and len(independent_authorities)==len(panels),'exact ordered optional independent authority inventory')
    out=[];seen=set()
    for p,a in zip(panels,independent_authorities):
        x=join_blue_panel(p,a);scope=x['join']['scope_id'];require(scope not in seen,'duplicate actual outer observer scope');seen.add(scope);out.append(x)
    return out
