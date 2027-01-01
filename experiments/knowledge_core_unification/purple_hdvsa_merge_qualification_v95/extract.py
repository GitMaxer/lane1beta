"""Extract exact P89 observed source and writer receipts, no reconstructed values."""
import argparse,base64,gzip,hashlib,json
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout

PINS={'train.jsonl.gz':'891fec4cab6b1881a1552a62fc73fd8977f91d083ae6c41c1700562de8333f1a',
      'teacher_A.json':'6ce4625f98393111e14d38a5ab22facdb0bb85c305823cd3d7abe60bd433b6ef',
      'initial.json':'999f79f1eb9518f7879ce50fb7f984e16f1bc6e71ebb0f9e10ababdd060a24ce',
      'postA.json':'cacede92f85e01948964115949419acbdfcf9000aa44746e64ccf185f9898f0f',
      'train.json':'322e6d27ff8aa26f8ede6716e341fe0601342d3f5b05b3358235c8eceaeb983c',
      'initial.pt':'3497e15e40b699cc4fa428353766ef90aad941ad4ca3044dc7ea5e8276455dd6',
      'postA.pt':'afd7823d3cb9473ab09f3819a659b7c43c0453b8164feff82b3b19bbe92242fc'}
FIELDS=('w_ca3_attractors','w_ca3_sdr','w_ca3_salience','sdr_column_usage')
def req(ok,msg):
    if not ok:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def fsha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def pack_tensor(t):
    a=t.detach().cpu().contiguous().numpy();req(np.isfinite(a).all(),'finite checkpoint tensor')
    b=a.tobytes();return dict(shape=list(a.shape),dtype=str(a.dtype),sha256=sha(b),b64=base64.b64encode(b).decode())
def tensor(x,shape=None):
    req(type(x)is dict and set(x)=={'shape','dtype','sha256','b64'} and x['dtype']=='float32','exact float32 receipt')
    b=base64.b64decode(x['b64'],validate=True);req(sha(b)==x['sha256'],'raw tensor receipt hash')
    a=np.frombuffer(b,dtype=np.float32).reshape(x['shape']).copy()
    req(np.isfinite(a).all() and (shape is None or tuple(a.shape)==shape),'tensor shape/finite')
    return torch.from_numpy(a)
def checkpoint(root,name):
    f=root/(name+'.pt');meta=json.load(open(root/(name+'.json')))
    req(f.stat().st_size==meta['file_bytes'] and fsha(f)==meta['file_sha'],'exact checkpoint file')
    payload=torch.load(f,map_location='cpu',weights_only=True,mmap=True)
    req(all(meta[k]==v for k,v in payload['meta'].items()) and data_sha256(payload['state'])==meta['state_sha'],'exact full actual checkpoint logical digest')
    a=payload['state']['core']['dendritic_plateau_readout']['attributes']
    out={k:pack_tensor(a[k]) for k in FIELDS}
    out['apical_min_resonance']=float(a.get('apical_min_resonance',DendriticPlateauMatrixReadout.apical_min_resonance))
    out['apical_min_resonance_origin']='checkpoint_override' if 'apical_min_resonance' in a else 'pinned_native_class_default'
    out['checkpoint']=meta
    return out
def extract(root):
    req(all(fsha(root/k)==h for k,h in PINS.items()),'exact P89 source file pins')
    teacher=json.load(open(root/'teacher_A.json'));rows=teacher['rows'];owner=teacher['owner']
    req(sha(canon(rows))==teacher['training_inventory_sha'] and len(rows)==12 and teacher['waves']==3 and teacher['mode']=='TEACHER_FIXTURE_ONLY_CONDITIONAL_NO_AUTHORITY','exact teacher source inventory')
    source={r['occurrence']:{k:r[k] for k in ('occurrence','owner','prompt','prompt_ids','source','source_span','task')} for r in rows}
    ledger_raw=gzip.decompress((root/'train.jsonl.gz').read_bytes())
    summary=json.load(open(root/'train.json'))
    req(sha(ledger_raw)==summary['native_ledger']['raw_sha'],'actual native ledger logical SHA')
    records=[json.loads(l) for l in ledger_raw.splitlines()]
    req(records[0]['stage']=='start' and records[-1]['stage']=='terminal' and records[-1]['status']=='A_TRAINED_ONLY' and not records[-1]['native_source_scope_authority'] and records[-1]['native_registry_lease'] is None,'no actual source authority')
    queries={(r['wave'],r['key']):r for r in records if r['stage']=='train_query'}
    writes=[r for r in records if r['stage']=='ca3_write']
    req(len(queries)==len(writes)==36,'actual complete observed source/write inventory')
    frames=[]
    for w in writes:
        q=queries[w['wave'],w['key']];s=source[w['key']]
        req(q['lesson']==w['lesson'] and q['source_ids']==s['prompt_ids'] and s['owner']==owner and w['mode']==q['mode']=='stock','actual exact source-writer join')
        req(rows[w['lesson']]['occurrence']==w['key'],'actual teacher source row order')
        # Retain exactly observed tensors; no values reconstructed from hashes.
        first_cleanup=next((x for x in q['events'] if x['stage']=='ca3_cleanup' and x['q'] is not None and x['sdr'] is not None),None)
        req(first_cleanup is not None,'actual source cleanup q/sdr absent')
        for x,shape in ((w['q'],(64,)),(q['q_raw'],(64,)),(q['q'],(64,)),(first_cleanup['q'],(64,)),(first_cleanup['sdr'],(2048,)),(w['pole_after'],(64,)),(w['sdr_after'],(2048,))):tensor(x,shape)
        if w['old_candidate'] is not None:
            tensor(w['old_candidate_pole'],(64,));tensor(w['old_candidate_sdr'],(2048,))
        # Stock replay training content is segregated. Candidate receives only
        # exact source fields and captured observed source geometry/IDs.
        src=dict(wave=w['wave'],lesson=w['lesson'],key=w['key'],q=w['q'],q_raw=q['q_raw'],q_prepared=q['q'],
                 stimulus_ids=w['stimulus_ids'],source=s,cleanup=dict(q=first_cleanup['q'],sdr=first_cleanup['sdr'],top_index=first_cleanup['top_index'],resonance=first_cleanup['resonance'],no_match=first_cleanup['no_match']))
        stock={k:w[k] for k in ('response_content_ids','gain','content_filtered','bank_before','bank_after','n_before','n_after','selected','old_candidate','old_cosine','old_candidate_pole','old_candidate_sdr','pole_after','sdr_after','salience_after')}
        frames.append(dict(source=src,stock_training_replay=stock))
    return dict(scope='P89 actual frozen world0 source and CA3 writer observations, no native source/role/fact authority',pins=PINS,owner=owner,seed=records[0]['seed'],runtime=records[0]['runtime'],native_ledger_sha=summary['native_ledger']['raw_sha'],observed_wave_summaries=[r for r in records if r['stage']=='wave_source_summary'],initial=checkpoint(root,'initial'),postA=checkpoint(root,'postA'),frames=frames)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('p89',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    x=extract(a.p89);a.out.write_bytes(gzip.compress(canon(x)+b'\n',compresslevel=9,mtime=0))
