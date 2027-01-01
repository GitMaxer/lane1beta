"""Independent actual native after-prep receipt/decoder geometry audit."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from fractions import Fraction
import numpy as np
from experiments.knowledge_core_unification.yellow.y437.audit import unpack

def audit(x):
    out=dict(seed=x['seed'],physical_ticks=sum(t['ticks'] for t in x['training']),chart_sha=x['chart_sha'],condition=x['condition'],phases={})
    for ph,rs in x['phases'].items():
        rr=[];first={}
        for r in rs:
            out['physical_ticks']+=r.get('anchor_ticks',r.get('physical_ticks',0));q=dict(source=r['source'],refused=r.get('refused'),anchor_ticks=r.get('anchor_ticks',0),arms=[])
            if not r['arms'] if 'arms' in r else True:rr.append(q);continue
            for a in r['arms']:
                report=a['read']['report'];assert report['registered_vocab_count']==50257 and a['read']['rollback_exact'];out['physical_ticks']+=report['physical_ticks'];p=a['prep'][0];assert len(a['prep'])==1
                rec=p['receipt'];run=p['run'];assert rec['source_pin']==run['source'] and rec['packet_sha']==run['field_sha'] and rec['native_sha'];f=a['read']['rows'][0];first[a['mode'],r['source']]=unpack(f['x']).astype(float)
                mode=a['mode'];doses=[];exact=True
                for rows in run['rows']:
                    mass=[]
                    for row in rows:
                        v=unpack(row['delivered']).reshape(-1);got=unpack(row['realized']).reshape(-1);exact &= bool(np.array_equal(v,got));mass.append(str(sum(Fraction(float(j)) for j in got)))
                    doses.append(mass)
                assert exact==p['exact_realized'];t=p['transport'];
                if t is not None:assert rec['status']=='qualified_observation' and exact and mode in ('event','neutral') and t['native_sha']==rec['native_sha'] and t['source_pin']==rec['source_pin']
                result=report['rows'][0];q['arms'].append(dict(mode=mode,ticks=report['physical_ticks'],prep_ticks=run['physical_ticks'],receipt=rec['status'],reason=rec['reason'],transport=t is not None,field_error=rec['max_error'],first_actual_event=f['event'],first_decoder_sha=f['x']['sha'],output=result['observed_output'],correct=result['completed_correct'],eos=result['learned_eos'],immediate_eos=result['immediate_eos'],actual_dose=doses,q_shift=float(np.linalg.norm(unpack(p['actual_q']).astype(float)-unpack(p['stock_q']).astype(float)))))
            es=next(a for a in q['arms'] if a['mode']=='event');ns=next(a for a in q['arms'] if a['mode']=='neutral');q['same_event_neutral_actual_dose']=es['actual_dose']==ns['actual_dose'];rr.append(q)
        ds={}
        for mode in ('stock','event','neutral','sham'):
            xs=[first[mode,r['source']] for r in rs if (mode,r['source']) in first];ds[mode]=float(np.linalg.norm(xs[0]-xs[1])) if len(xs)==2 else None
        out['phases'][ph]=dict(sources=rr,source_first_decoder_distances=ds)
    return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('inputs',type=Path,nargs='+');a=p.parse_args();out=[]
 for f in a.inputs:
    x=json.loads(f.read_text());assert x['status']=='complete';r=audit(x);r['raw_sha']=sha256(f.read_bytes()).hexdigest();out.append(r);print(x['seed'],r['physical_ticks'],{k:v['source_first_decoder_distances'] for k,v in r['phases'].items()},flush=True)
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
