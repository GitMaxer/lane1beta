"""Actual P89 postA Flat owner, 15 fixed prompts x 2 arms.
Source scope candidate only; native greedy decoder, no target or apical override.
"""
import argparse,contextlib,gzip,hashlib,json,sys,types
from pathlib import Path
import torch
from audit100 import make,ledger,need,sha,observed_scope
from scope_completion import FIELDS
from ziwago.organism.trainer_handoff import data_sha256
PANEL=(0,3,6,9,12,15,1,4,7,10,13,16,36,73,74)
RETENTION_PANEL=tuple(range(18,36))
ARMS=('stock','scoped')
def run(a):
    # Prior exact native probe supplies setup, checkpoint and full-score logger.
    sys.path.insert(0,str(a.p89_code))
    import native89 as p89
    teacher,old,cand,source_only,_,_,_=make(a.core)
    # Training target IDs and payload are not consumed by generator/selector.
    del teacher,source_only
    pin_bank=cand.bank.digest()
    packet=json.load(open(a.core/'free.json'));rows=packet['rows'];owner=packet['owner']
    historical=ledger(a.core/'postA.native.jsonl.gz')
    prior={r['case']:r['actual'] for r in historical if r['stage']=='native_free'}
    old_receipts={r['case']:r for r in ledger(a.core/'postA.receipts.jsonl.gz')}
    a.seconds=900
    torch,Flat,Pair,nr,observe,ar,cap,core,guard,start=p89.setup(a)
    out={}
    try:
        meta=p89.load_checkpoint(core,torch,nr,a.core/'postA.pt',owner)
        pin=meta['state_sha'];w=meta['W_sha'];tick=meta['tick'];ro=core.dendritic_plateau_readout
        need(all(torch.equal(getattr(ro,k),getattr(old,k)) for k in FIELDS),'actual owner bank exact')
        original=ro.clean_up_stimulus_in_ca3_attractor
        with nr.ExternalEvaluationBackupCache()as ca:
            for index in (RETENTION_PANEL if a.retention_panel else PANEL):
                r=rows[index];prompt=r['prompt'];scope=observed_scope(owner,prompt);known=scope in cand.map
                for arm in ARMS:
                    guard();records=[]
                    def cleanup(q,*args,**kwargs):
                        if arm!='scoped' or not known:return original(q,*args,**kwargs)
                        sdr=kwargs.get('q_sdr2048',args[0]if args else None)
                        d=cand.cleanup(prompt,q,sdr,kwargs.get('recent_poles'),owner=owner)
                        need(d.status in ('CANDIDATE','NO_MATCH'),'actual known scope candidate declines invalid input')
                        # Native owner address telemetry must not be forged with
                        # shadow row index. Native downstream reverse lookup
                        # remains unaltered against actual stock bank.
                        idx,res,sal,no_match,boost=d.telemetry
                        ro.last_top_pole_idx=-1
                        if d.status=='CANDIDATE':
                            stock_idx,stock_res=ro.resolve_episode_pole(d.vector)
                            if stock_idx is not None and torch.equal(ro.w_ca3_attractors[stock_idx],d.vector):
                                ro.last_top_pole_idx=stock_idx
                        ro.last_top_pole_resonance=res
                        ro.last_top_pole_salience=sal
                        ro.last_ca3_no_match=no_match
                        ro.last_consolidated_boost_applied=boost
                        records.append(dict(row=d.row,status=d.status,score=d.score,q_sha=data_sha256(q),
                                            sdr_sha=data_sha256(sdr),native_row=ro.last_top_pole_idx))
                        return d.vector,list(d.candidates)
                    original_encode=core.encode_text;enc=[]
                    def encode(text):
                        ids=original_encode(text)
                        if text==prompt:enc.append(list(ids))
                        return ids
                    need(core.chemistry.tick==tick,'pre-probe clock')
                    with core.evaluation_context(strict_content=True,external_backup_cache=ca):
                        with contextlib.ExitStack()as stack:
                            stack.enter_context(ar.hook(core,'encode_text',encode))
                            if arm=='scoped' and known:stack.enter_context(ar.hook(ro,'clean_up_stimulus_in_ca3_attractor',cleanup))
                            ev=stack.enter_context(cap.observe_source(core,'stock'))
                            score,obs=stack.enter_context(observe(core,[],p89.IDS,0))
                            g=core.pure_neural_generate_response(prompt,max_tokens=16,use_ngrams=False,
                                  enable_multi_hop=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=0,
                                  release_adaptation=False,query_preparation_mode='native')
                        end=int(core.chemistry.tick)
                        nr.verify_recovered_rollout(core,types.SimpleNamespace(prompt=prompt),g,obs,start_tick=tick,end_tick=end,max_tokens=16,recovery=0,release=False)
                        need(enc and all(x==r['prompt_ids']for x in enc),'consumed BPE exact')
                        phys=[e for e in ev if e['stage']=='physical'];need([v['tick']for v in phys]==list(range(tick+1,end+1)),'every native tick exact observed')
                        prep=next(x for x in ev if x['stage']=='preparation');sel=next(x for x in ev if x['stage']=='selected_query')
                        de=[x for x in ev if x['stage']=='decoder_component']
                        evhash=[sha(p89.canon(x))for x in phys]
                        rec=dict(index=index,case_hash=sha(r['case'].encode()),known=known,
                                 ticks=end-tick,decisions=list(g['selected_decoder_decision_token_ids']),
                                 finish=g['generation_finish_reason'],score_shas=[x['score_f32_sha256']for x in score],
                                 eventful=[x['eventful']for x in obs],feature_shas=[x['feature_sha256']for x in score],
                                 q_sha=prep['q']['sha256'],pole_count=len(prep['poles']),poles=[x['sha256']for x in prep['poles']],
                                 decoder_sha=[x['q']['sha256']for x in de],physical_sha=evhash,
                                 apical=[{k:x['context'].get(k)for k in ('ca3_cue_available','ca3_match_resonance','ca3_pole_idx','ca3_trace_status')}for x in g['token_evidence_trace']],
                                 scoped_calls=records,native_selected_indices=sel['indices'])
                    need(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick and cand.bank.digest()==pin_bank,'exact owner and candidate restore')
                    rec['owner_restore_exact']=True
                    if arm=='stock':
                        hist=prior[r['case']];hs=old_receipts[r['case']]['decisions']
                        need(rec['decisions']==hist['decisions'] and rec['ticks']==hist['physical_ticks'] and rec['finish']==hist['finish'] and
                             rec['score_shas']==[x['score_f32_sha256']for x in hs] and rec['feature_shas']==hist['feature_sha'],
                             'actual stock raw parity vs original P89')
                        rec['stock_historical_parity']=True
                    out.setdefault(str(index),{})[arm]=rec
                    if arm=='scoped':
                        s=out[str(index)]['stock']
                        rec['same_as_stock_scores']=rec['score_shas']==s['score_shas']
                        rec['same_as_stock_output']=rec['decisions']==s['decisions'] and rec['finish']==s['finish']
                        rec['same_as_stock_phys']=rec['physical_sha']==s['physical_sha']
                        if not known:
                            need(rec['same_as_stock_scores']and rec['same_as_stock_output']and rec['same_as_stock_phys']and not rec['scoped_calls'],'unsupported stock exact')
                    print(index,arm,known,rec['ticks'],rec['pole_count'],rec['finish'],rec['same_as_stock_scores']if arm=='scoped'else None,flush=True)
                    # Atomic bounded progress: retains only sanitized hashes and
                    # scalar evidence; no original scores or tensor arrays.
                    a.out.write_text(json.dumps(dict(status='RUNNING',owner_sha=pin,W_sha=w,records=out),sort_keys=True,allow_nan=False,indent=2)+'\n')
        summary=dict(status='COMPLETE',owner_sha=pin,W_sha=w,records=out)
        a.out.write_text(json.dumps(summary,sort_keys=True,allow_nan=False,indent=2)+'\n')
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('repo','assets','core','p89-code','out'):p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument("--retention-panel",action="store_true")
    run(p.parse_args())
