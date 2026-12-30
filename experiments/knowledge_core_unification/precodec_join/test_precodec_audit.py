import copy,torch,pytest
from torch.nn import functional as F
from precodec_audit import verify,join_call,stage_comparison,packet,pack
from fixtures import make_row,panel,raw

def q():return F.normalize(torch.linspace(-1,1,64),dim=0)
def test_actual_native_codec_normal_bypass_and_independent_fp64():
    for mode in ('normal','bypass'):
        x=make_row(q(),mode=mode,direct_apical=True);r=verify(x);assert r['mix']['exact_fp32_mix']and r['codec']['exact'];assert r['mix']['apical_route']=='EXACT_OBSERVED_DIRECT_CUE';assert r['mix']['independent_fp64']['mesh_max_abs']<1e-6

def test_exact_tiny_source_contribution_is_not_authority():
    tiny=torch.zeros(64);tiny[4]=1e-8;x=make_row(q(),readout=tiny);r=verify(x);v=r['mix']['source_mass']['readout_context'];assert v['raw_norm']<1e-7 and abs(v['mixed_norm']-1)<1e-7;assert r['source_current']=='UNASSESSED'and not r['execution_permitted']

def test_self_consistent_wrong_native_raster_rejected():
    x=make_row(q());r=packet(x['encoded_raster']);r[0,0]=1-r[0,0];x['encoded_raster']=x['decoded_raster']=pack(r)
    with pytest.raises(ValueError,match='TTFS law'):verify(x)

def test_wrong_mix_and_false_source_claim_rejected():
    x=make_row(q());y=copy.deepcopy(x);t=packet(y['mesh_base_state']);t[0]+=1;y['mesh_base_state']=pack(t)
    with pytest.raises(ValueError,match='mix law'):verify(y)
    for k,val in (('source_claim',True),('source_current','CURRENT'),('execution_permitted',True)):
        y=copy.deepcopy(x);y[k]=val
        with pytest.raises(ValueError,match='must not claim'):verify(y)

def test_signed_zero_raw_digest_and_strict_shape():
    x=pack(torch.zeros(64));x['typed_sha256']='0'*64
    with pytest.raises(ValueError,match='typed'):packet(x)
    y=pack(torch.zeros(64));y['shape']=[True,64]
    with pytest.raises(ValueError,match='schema'):packet(y)

def test_actual_join_pos0_source_pole_apical_physical_read_and_raw_score():
    x=make_row(q(),direct_apical=True);p,a=panel(x,q());r=join_call(x,p,a);j=r['join'];assert j['selected_row']==0 and j['q_is_selected_pole']and j['apical']=='SCOPED_POS0_SELECTED_POLE_CUE_JOIN'and j['actual_routed_spikes']==[1]*4 and j['actual_final_zonal']==[1]*4 and j['score_status']=='OBSERVED_FULL_SCORE_BYTES';assert j['source_current']=='UNASSESSED'and not j['execution_permitted']

def test_foreign_partial_duplicate_and_wrong_actual_frame():
    x=make_row(q());p,a=panel(x,q());y=copy.deepcopy(p);y['key']='other'
    with pytest.raises(ValueError,match='outer source'):join_call(x,y,a)
    y=copy.deepcopy(p);y['events']=[z for z in y['events']if z['stage']!='decoder_component']
    with pytest.raises(ValueError,match='decoder component'):join_call(x,y,a)
    y=copy.deepcopy(p);next(z for z in y['events']if z['stage']=='physical'and z['tick']==14)['tick']=13
    with pytest.raises(ValueError,match='physical inventory'):join_call(x,y,a)
    y=copy.deepcopy(p);next(z for z in y['events']if z['stage']=='physical'and z['tick']==14)['input']=raw(q())
    with pytest.raises(ValueError,match='physical input'):join_call(x,y,a)

def test_wrong_selected_row_and_eligibility_no_synthetic_authority():
    x=make_row(q(),direct_apical=True);p,a=panel(x,q());y=copy.deepcopy(p);y['scoped'][0]['row']=1
    with pytest.raises(ValueError,match='source-selected row'):join_call(x,y,a)
    aa=copy.deepcopy(a);aa['eligible']=[]
    with pytest.raises(ValueError,match='independent eligibility'):join_call(x,p,aa)
    r=join_call(x,p,None);assert r['join']['source_evidence']=='SCOPED_SELECTION_OBSERVATION_ONLY'and r['join']['source_current']=='UNASSESSED'

def test_bypass_stage_comparison_excludes_missing_codec():
    a=make_row(q(),mode='bypass');b=make_row(q().roll(1),mode='bypass');r=stage_comparison(a,b);assert r['equal']['encoded_raster']is None and not r['observed_ttfs_collision']

def test_normal_missing_and_duplicate_events_refused_even_self_consistent_hash():
    for flavor in ('silent','duplicate'):
        x=make_row(q());r=packet(x['encoded_raster']);idx=int(r[:,0].argmax());r[idx,0]=0 if flavor=='silent'else 1
        if flavor=='duplicate':r[(idx+1)%81,0]=1
        x['encoded_raster']=x['decoded_raster']=pack(r)
        with pytest.raises(ValueError,match='TTFS law'):verify(x)

def test_exact_embedded_scope_wrong_arm_duplicate_refused():
    from precodec_audit import join_blue_panel,join_blue_inventory
    x=make_row(q(),scope='A:off:case-1');p,a=panel(x,q());p.update(tag='A',mode='off',source_residual=[x]);r=join_blue_panel(p,a);assert r['join']['source_scope_id_join']=='EXACT_EMBEDDED_OUTER_PANEL_DECLARATION';assert not r['execution_permitted']
    wrong=copy.deepcopy(p);wrong['mode']='other'
    with pytest.raises(ValueError,match='scope declaration'):join_blue_panel(wrong,a)
    wrong=copy.deepcopy(p);wrong['source_residual']*=2
    with pytest.raises(ValueError,match='one embedded'):join_blue_panel(wrong,a)
    with pytest.raises(ValueError,match='duplicate actual'):join_blue_inventory((p,p),(a,a))

def test_positive_exact_selected_query_pole_identity_mismatch():
    from precodec_audit import join_blue_panel
    x=make_row(q(),scope='A:off:case-1');p,a=panel(x,q());p.update(tag='A',mode='off',source_residual=[x]);other=q().roll(1);p['events'][0]['poles']=[raw(other)];p['scoped'][0]['selected_sha']=__import__('ziwago.organism.trainer_handoff',fromlist=['data_sha256']).data_sha256(other)
    with pytest.raises(ValueError,match='selected q/pole identity'):join_blue_panel(p,a)
