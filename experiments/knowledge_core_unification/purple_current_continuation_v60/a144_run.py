"""One fixed prior P27/P42 seed2963 context/dose schedule; fact-mode P60 vs ordinary.
No training treatment, no retune, source current, actual free native prefix only.
"""
import argparse,gzip,hashlib,importlib.util,inspect,json,random,resource,shutil,sys,tempfile,time
from pathlib import Path
import numpy as np
import torch
import relation_preflight as prep
import relation_writer as rw
import relation_query as rq
import panel as rp
import role_native_pilot as orig
from gate import ContinuationRelationQuery,verify_pins
from acquired_position_runner import available
from ziwago.organism.trainer_handoff import data_sha256
from live_run import compact

def run(a):
    verify_pins(a.repo)
    pins=json.loads(Path(__file__).with_name('a144_training_pins.json').read_text())
    for name,h in pins['files'].items():
        if hashlib.sha256((a.repo/name).read_bytes()).hexdigest()!=h:raise RuntimeError('training helper pin mismatch: '+name)
    base=a.repo/'experiments/knowledge_core_unification'
    sys.path[:0]=[str(base/'purple_context_v19'),str(base/'purple_context_v27')]
    spec=importlib.util.spec_from_file_location('p60_prior_p27',base/'purple_context_v27/run.py')
    p27=importlib.util.module_from_spec(spec);spec.loader.exec_module(p27)
    p19=p27.p19
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(2963);np.random.seed(2963);torch.manual_seed(2963)
    _,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
    start=time.monotonic()
    def guard():
        if time.monotonic()-start>a.seconds or available()<1300*1024 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>2250*1024:
            raise RuntimeError('bounded native owner resource guard')
    if available()<2900*1024:raise RuntimeError('native start resource guard')
    rawhash=hashlib.sha256();line_count=0;writer=None;credit=None
    with gzip.open(a.raw,'wb',compresslevel=2)as raw,tempfile.TemporaryDirectory(prefix='p60-a144-')as tmp:
        def emit(x):
            nonlocal line_count
            b=(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
            rawhash.update(b);line_count+=1;raw.write(b)
        dst=Path(tmp)/'data/gpt2';dst.mkdir(parents=True)
        for f in orig.ar.ASSETS:shutil.copyfile(a.assets/'data/gpt2'/f,dst/f)
        core=Flat(root=Path(tmp),workers=1,cpu_threads=1,seed=2963,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
        try:
            guard();core.spiking_language_loop.ensure_tokens(list(range(50257)));nr.check_vocab(core,list(range(50257)))
            core.life.cfg.language_full_window=True;core.life.cfg.validate_controls();assert core.life.cfg.ticks_per_token==4
            events=rp.source_panel();facts=rp.observed_facts();rows=prep.freeze(core,events,facts);mapping={r['key']:r for r in rows}
            targets={r['key']:list(r['response_ids'])+[orig.ar.EOS] if r['response'] is not None else [] for r in rows}
            held=[x for x in rows if x['split']in ('held_wrapper','held_inverse_combo')];negative=[x for x in rows if x['split']=='negative']
            assert len(held)==16 and len(negative)==6
            pristine=nr.digest(core);writer=rw.RelationWriter(core,events,facts);trainq=rq.RelationQuery(core,writer,'context',emit)
            credit=p19.NativeCredit(core,writer,trainq,'dose')
            emit(dict(stage='start',seed=2963,owner=pristine,credit='dose',schedule='fixed six prior waves, repetition1-3 twice'))
            # Same original initial evaluations as P27/P42, exact restore before training.
            p19.assay(core,Flat,held[:2],writer,None,'stock',nr,observe,GenerationCase,score_raw,'pristine-stock',guard,targets)
            pre=p19.assay(core,Flat,held,writer,trainq,'context',nr,observe,GenerationCase,score_raw,'initial',guard,targets)
            assert nr.digest(core)==pristine and core.chemistry.tick==0 and not writer.rows
            strict_initial=all(z['exact'] is False and z['ranks'] and z['ranks'][0]['eventful']for z in pre)
            waves=[]
            for wave in range(1,7):
                guard();schedule=[mapping[q.source_id]for q in rp.native_schedule(events,((wave-1)%3)+1)]
                wave_row=p27.train_wave(core,Flat,schedule,Pair,wave,writer,trainq,credit,emit,nr,guard,targets)
                assert wave_row['fact_counts']['events']==24*wave and wave_row['fact_counts']['facts']==12 and wave_row['source_rows']==8
                waves.append(dict(wave=wave,actual=wave_row['actual'],bank=wave_row['bank'],source_rows=wave_row['source_rows'],fact_counts=wave_row['fact_counts']))
            assert core.chemistry.tick==1440
            post=nr.digest(core);w=data_sha256(core.spiking_language_loop.w_projector)
            scored=sum(z['actual']['scored']for z in waves)
            # P42 seed2963 dose reports 263 native scored updates. Do not silently
            # replace or retune an owner if this aggregate differs.
            assert scored==263,('prior schedule aggregate',scored)
            stock=p19.assay(core,Flat,held,writer,trainq,'context',nr,observe,GenerationCase,score_raw,'A6-context-stock',guard,targets)
            prior_match=sum(z['exact']is True for z in stock)==0 and sum(z['ranks'][0]['eventful']for z in stock)==0
            assert prior_match,'P42 A6 context stock aggregate mismatch'
            # Identical ordinary/candidate fact-mode inference. Existing orig.panel
            # calls native pure_neural_generate_response, cap1 and release=True.
            # This is a new fixed fact-mode paired panel, NOT P42 cap1 context panel.
            ordinary=rq.RelationQuery(core,writer,'fact',emit)
            candidate=ContinuationRelationQuery(core,writer,'fact',emit)
            arms={}
            for name,q in (('ordinary',ordinary),('candidate',candidate)):
                guard();panel=orig.panel(core,Flat,held+negative,list(range(50257)),nr,observe,GenerationCase,score_raw,name,'fact',q,emit,guard,max_tokens=3)
                arms[name]=compact(panel)
                assert nr.digest(core)==post and data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==1440
                print('arm',name,'exact',sum(z['exact']is True for z in arms[name].values()),'gate',sum(z['stage']=='p60_retry_admission'for r in arms[name].values() for z in r['scoped']),flush=True)
            checks=[]
            for key,base in arms['ordinary'].items():
                c=arms['candidate'][key]
                assert base['ranks'][0]==c['ranks'][0] and base['receipts'][0]==c['receipts'][0],key
                assert c['actual']['physical_ticks']<=base['actual']['physical_ticks'],key
                gates=[z for z in c['scoped'] if z['stage']=='p60_retry_admission']
                if key.startswith('neg-'):assert not any(z['admitted']for z in gates),key
                refused=[z for z in gates if not z['admitted']]
                if not refused:
                    assert base['ranks']==c['ranks'] and base['receipts']==c['receipts'],key
                else:
                    pos=refused[0]['pos'];assert pos>=1 and len(c['receipts'])==pos+1
                    assert base['receipts'][:pos]==c['receipts'][:pos] and base['ranks'][:pos]==c['ranks'][:pos]
                    cr=c['receipts'][pos];br=base['receipts'][pos]
                    assert len(cr['windows'])==1 and not cr['eventful'] and cr['windows'][0]==br['windows'][0]
                checks.append(dict(key=key,onset_exact=True,all_unintervened_exact=not refused,gates=gates,
                    ordinary_ticks=base['actual']['physical_ticks'],candidate_ticks=c['actual']['physical_ticks'],
                    ordinary_exact=base['exact'],candidate_exact=c['exact']))
            emit(dict(stage='terminal',owner=post,W=w,exact_restore=True,release=False,semantic_claim=False))
            return dict(seed=2963,credit='dose',strict_initial=strict_initial,waves=waves,train_ticks=1440,train_scored=scored,
                prior_p42_aggregate_match=prior_match,owner_exact_restore=True,arms=arms,checks=checks,
                raw_sha256=rawhash.hexdigest(),raw_lines=line_count,release=False,scope='one repeated prior A144 training schedule, actual free fact-mode cap1 paired release adaptation; no training treatment or general semantic acquisition claim')
        finally:
            if credit is not None:credit.bank.close()
            if writer is not None:writer.close()
            core.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seconds',type=int,default=1800);a=p.parse_args()
    a.out.write_text(json.dumps(run(a),sort_keys=True,indent=2,allow_nan=False)+'\n')
