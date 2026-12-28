"""First overnight wave: actual native BPE and VSA input degradation/repair."""
import argparse,hashlib,json,subprocess,time
from pathlib import Path
import torch
from fixtures import PAIRS,PREFIXES
from span import raw_bytes,recover,byte_ids,encode_exact,span_view,unit
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.cognition.language.parts.readout_math import ReadoutMath
PIN='4aa429014f4a06ddc96b5140081389e98d477b6b'
ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
def digest(x):return hashlib.sha256(x).hexdigest()
def thash(x):return digest(x.detach().cpu().contiguous().numpy().tobytes())
def native(c,ids):return unit(c.compute_stimulus_vec64(list(ids)))
@torch.no_grad()
def measure(c,t):
    ids=tuple(c.encode_text(t));b,s=recover(c._id_to_token_raw,ids);assert s==' '+t.strip()
    by=byte_ids(b);assert raw_bytes(c._id_to_token_raw,by)==b
    exact=encode_exact(s);assert exact==ids
    f=tuple(c.clause_content_ids(list(ids)))
    q=native(c,ids);qb=native(c,by);filtered=native(c,f or ids)
    span,report=span_view(c,ids);span_b,report_b=span_view(c,by)
    assert report==report_b and thash(span)==thash(span_b)
    selected_bytes=len(raw_bytes(c._id_to_token_raw,f))
    return dict(text=t,ids=ids,bytes_hex=b.hex(),filtered_ids=f,byte_ids=by,full_bytes=len(b),selected_bytes=selected_bytes,invalid_fragment_count=sum('\ufffd' in c.decode_token(i) for i in ids),native_same_bytes_cos=float(torch.dot(q,qb)),native_same_bytes_exact=thash(q)==thash(qb),span_same_bytes_exact=thash(span)==thash(span_b),span=report,raw_sha=thash(q),filtered_sha=thash(filtered),span_sha=thash(span)),dict(full=q,filtered=filtered,span=span)
@torch.no_grad()
def bank(seed,ids,qs,labels):
    ro=DendriticPlateauMatrixReadout(d_vec=64,d_dend=8192,seed=seed+1405)
    written=[];status=[]
    for source,q,y in zip(ids,qs,labels):
        i=ReadoutBanks._imprint_ca3_pole(ro,q,list(source),[y],1.5)
        written.append(i);status.append(ro.register_episode_trace(i,[y,50256]))
    retrieves=[]
    for source,q in zip(ids,qs):
        ReadoutMath.clean_up_stimulus_in_ca3_attractor(ro,q,q_sdr2048=ReadoutMath.compute_cortical_sdr2048(list(source),normalize=False))
        retrieves.append(int(ro.last_top_pole_idx))
    return dict(written=written,status=status,shared=written[0]==written[1],old_intact=ro.episode_trace(written[0])==[labels[0],50256],both_rows_correct=retrieves==written,retrieved=retrieves)
def run(a):
    assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
    assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
    assets={n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS};assert assets==ASSETS
    torch.set_num_threads(1);torch.set_num_interop_threads(1);rows=[];t0=time.monotonic()
    for seed in (71,72):
        c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
        c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
        for scope,prefix in enumerate(PREFIXES):
            for name,a0,b0,equiv in PAIRS:
                left,qa=measure(c,prefix+a0);right,qb=measure(c,prefix+b0)
                assert left['bytes_hex']!=right['bytes_hex']
                labels=(4077,4077) if equiv else (4077,7872)
                r=dict(seed=seed,prefix=scope,family=name,unicode_equivalent=equiv,inputs=[left,right],filtered_equal=left['filtered_ids']==right['filtered_ids'],filtered_nonempty=bool(left['filtered_ids']) and bool(right['filtered_ids']),span_source_key_distinct=left['span']['bytes_sha']!=right['span']['bytes_sha'])
                for arm in ('full','filtered','span'):
                    ids=[x['filtered_ids'] or x['ids'] for x in (left,right)] if arm=='filtered' else [x['ids'] for x in (left,right)]
                    q=[qa[arm],qb[arm]]
                    r[arm]=dict(cos=float(torch.dot(*q)),equal=thash(q[0])==thash(q[1]),**bank(seed,ids,q,labels))
                rows.append(r)
            print(seed,scope,'done',round(time.monotonic()-t0,2),flush=True)
        assert int(c.chemistry.tick)==0 and int(c.moe_cortex.global_clock_tick)==0 and int(c.moe_cortex.synaptic_mesh.total_steps)==0
    out=dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=assets,fixture_sha256=digest(Path(__file__).with_name('fixtures.py').read_bytes()),torch_version=torch.__version__,physical_ticks=0,rows=rows,elapsed=time.monotonic()-t0)
    with a.out.open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')
    print('done',len(rows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
