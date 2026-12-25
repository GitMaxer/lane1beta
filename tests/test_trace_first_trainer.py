"""CPU entry-point integration on a tiny actual Flat runtime fixture.

Small fixture vocabulary and deterministic stand-in VSA only; no native
language-quality claim and no production checkpoint. No GPU or deployment.
"""
import hashlib
import copy
import pytest
import torch
from ziwago.cortex import trace_first_trainer as tr
from ziwago.cognition.language import trace_corpus as tc
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.native_slot_bundle import export_native_bundle
from tools.prepare_trace_corpus import synthetic_rows


def _encode(s):
    return [int.from_bytes(hashlib.sha256(w.encode()).digest()[:2],'big')%31 for w in s.split()]


def _sdr(t):
    codes=torch.zeros(8,256)
    for i in range(8):
        codes[i,[(int(t)*13+i*11+j*37)%256 for j in range(5)]]=1
    return codes.reshape(2048)


@pytest.fixture
def tiny(monkeypatch):
    from test_v19_spiking_language import tiny_core
    c=tiny_core()
    c.moe_cortex=SparselyGatedCorticalMoE(2,128,64,seed=19)
    c.spiking_language_loop=CoincidenceLanguageLoop(c.moe_cortex,seed=20)
    c.spiking_language_loop.ensure_tokens(list(range(32)))
    c.vsa_encoder.encode_token_id=_sdr
    c.encode_text=_encode
    monkeypatch.setattr(tr,'VOCAB',32);monkeypatch.setattr(tc,'VOCAB_SIZE',32)
    monkeypatch.setattr(tr,'EOS_ID',31);monkeypatch.setattr(tc,'EOS_ID',31)
    return c


def _corpus():
    rows=list(synthetic_rows(3))
    for i,row in enumerate(rows):row['split']=('train','dev','reserve')[i//4]
    return tc.compile_records(rows,_encode,tokenizer_sha256='a'*64)


def test_annotated_stream_target_is_not_feature_and_role_only_on_onset(tiny):
    corpus=_corpus(); cfg=tr.TraceFitConfig(annotated_input=True,groups=16,context_tokens=64,sequence_length=2,batch_size=3)
    # Altering only answer/foil must not alter compiled annotation.
    src=list(synthetic_rows(1))[0];src['split']='train';other=copy.deepcopy(src)
    other['response']='modified';other['foil']='negative'
    left=tc.compile_records([src],_encode,tokenizer_sha256='a'*64).records[0]
    right=tc.compile_records([other],_encode,tokenizer_sha256='a'*64).records[0]
    assert torch.equal(tr._encode_annotation(left.trace_annotation(),_sdr),tr._encode_annotation(right.trace_annotation(),_sdr))
    stream=tr.TraceBatchStream(corpus,'train',cfg,_sdr)
    marks=0
    for x,y,v,m,trace,p,foil,fm in stream.iter():
        assert (p<=v).all() and (fm.squeeze(-1)<=m).all()
        assert (trace[p].count_nonzero(dim=(-1,-2))==40).all()
        assert not trace[~p].any()
        marks+=int((p&m).sum())
    assert marks==len(corpus.shard('train'))
    with pytest.raises(ValueError,match='reserve'):
        tr.TraceBatchStream(corpus,'reserve',cfg,_sdr)
    with pytest.raises(ValueError,match='curriculum'):
        tr.TraceBatchStream(corpus,'train',cfg,_sdr,keys=[corpus.shard('dev')[0].key])


@pytest.mark.parametrize('annotated,scope',[(False,'decoder_only'),(True,'full')])
def test_trace_entrypoint_exact_anchor_and_bounded_fit(tiny,tmp_path,annotated,scope):
    corpus=_corpus();path=tmp_path/'private-anchor.pt';receipt=save_trace_anchor(tiny,path)
    cfg=tr.TraceFitConfig(max_positions=6,max_dev_positions=5,groups=16,sequence_length=3,context_tokens=64,batch_size=2,
                          annotated_input=annotated,scope=scope,chunk=16,max_seconds=30)
    train_records=corpus.shard('train')
    curriculum={'candidates':[tc.CurriculumCandidate(r.key,r.component_id,('role',),(1.,float(i+1)),1.) for i,r in enumerate(train_records)],
                'options':{'budget':float(len(train_records)),'max_per_family':len(train_records)}}
    cal=None
    if scope=='full':
        rates=torch.zeros(2,2,128);rates[:,0,0]=1
        cal={'runtime_sha256':receipt['anchor']['runtime_sha256'],'corpus_records_sha256':corpus.manifest['records_sha256'],
             'traces':[{'record_key':train_records[0].key,'afferents':torch.ones(2,64),'native_read':torch.zeros(2,516),'native_rates':rates}]}
    export,candidate,report=tr.fit_trace_first(tiny,corpus,anchor_path=path,anchor_receipt=receipt,config=cfg,curriculum=curriculum,calibration=cal)
    assert report['status']=='NOT_ACCEPTED' and report['anchor_verified'] and report['actual_native_ticks']==0
    assert report['attempted_positions']==6 and 0<report['accepted_eventful_positions']<=report['accepted_batch_positions']<=6
    assert report['after']['positions']==5 and not report['reserve_evaluated'] and report['x'] is None
    assert report['curriculum']['selected_records']==len(train_records) and 'decoder_sll' in report['changed_slots']
    assert report['input_mode']==('annotated_oracle_input' if annotated else 'raw_text_only')
    if annotated:
        assert report['role_scored_positions']>0 and report['raw_text_control']['after']['positions']==5
        assert report['calibration_zones_observed']==1 and report['calibration_active_steps_per_zone']==[2,0]
    else:assert report['role_scored_positions']==0 and report['changed_slots']==['decoder_sll']
    assert set(candidate['packages'])=={'cortex/0','cortex/1','mesh','decoder_sll'}
    assert candidate['source_export_sha256']==export['export_sha256']
    assert export_native_bundle(tiny)['export_sha256']==export['export_sha256']
    with pytest.raises(ValueError,match='digest'):
        bad=copy.deepcopy(corpus);bad.manifest['records_sha256']='bad'
        tr.fit_trace_first(tiny,bad,anchor_path=path,anchor_receipt=receipt,config=cfg)


def test_role_gate_changes_next_history_not_earlier_token(tiny):
    from ziwago.cortex.reduced_mesh_readout import ReducedMeshReadout
    h=ReducedMeshReadout(tiny.moe_cortex.synaptic_mesh,tiny.spiking_language_loop,16)
    g=torch.Generator().manual_seed(7);a=torch.rand(1,3,2,16,generator=g)*.7
    route=torch.softmax(torch.rand(1,3,2,generator=g),-1);u=torch.randn(1,3,64,generator=g)
    normal,e,_=h.features(a,route,u)
    trace=torch.zeros(1,3,8,256);trace[0,1]=_sdr(1).reshape(8,256)
    no,_,_=h.features(a,route,u,role_trace=trace,role_present=torch.zeros(1,3,dtype=torch.bool))
    assert torch.equal(normal,no)
    active=torch.tensor([[False,True,False]])
    role,_,_=h.features(a,route,u,role_trace=trace,role_present=active)
    assert e.all() and torch.equal(normal[:,0],role[:,0])
    torch.testing.assert_close(role[:,1,:128],normal[:,1,:128]*.25)
    assert not torch.allclose(normal[:,2,64:128],role[:,2,64:128])


def test_real_ccl_adapter_feasible_and_vacuous_protection_rejected():
    from types import SimpleNamespace as NS
    base=torch.full((8,4),.5);cap=torch.full_like(base,.2);mask=torch.ones_like(base,dtype=torch.bool)
    release=torch.tensor([.5,1.,.75,0.]).expand_as(base)
    new=base+torch.tensor([.125,-.0625,.03125,0.]).expand_as(base)
    core=NS(moe_cortex=NS(columns=[NS(w_ff=NS(u_syn=release,stp_gain=1.,mask=mask))]))
    model=NS(paths={'w_ff':NS(mask=mask[None],cap=cap[None],g=2,p=4)})
    orig={'original':{'runtime_sha256':'test'},'weights':{'cortex/0':{'w_ff':base}}}
    proposed={'cortex/0':{'w_ff':new.clone()}}
    x=torch.tensor([[1.],[1.],[0.],[0.]])
    def p(old):return {'runtime_sha256':'test','paths':{'cortex/0':{'w_ff':{'inputs':old}}}}
    r=tr._protected_lift(core,orig,model,proposed,p(x)); assert r['cortex/0/w_ff']['max_group_residual']==0
    assert torch.equal((proposed['cortex/0']['w_ff']-base)*release@x,torch.zeros(8,1))
    assert r['cortex/0/w_ff']['protected_columns']==1
    with pytest.raises(ValueError,match='nonzero'):
        tr._protected_lift(core,orig,model,proposed,p(torch.zeros(4,1)))
    with pytest.raises(ValueError,match='conflicts'):
        tr._protected_lift(core,orig,model,proposed,p(torch.tensor([[1.],[0.],[0.],[0.]])))
