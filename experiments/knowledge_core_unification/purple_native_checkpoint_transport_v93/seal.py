"""Seal actual result receipts without publishing generated local filesystem paths.
Strict native digest/value comparisons are computed on complete original data;
only public diff display path is replaced by its exact typed/string hash.
"""
import argparse,gzip,hashlib,json
from pathlib import Path
import torch
from ziwago.organism.trainer_handoff import data_sha256
from transport import file_sha,sha


def require(c,m):
    if not c:raise ValueError(m)


def scan_generated_checkpoint(path):
    obj=torch.load(str(path),map_location='cpu',weights_only=True,mmap=True)
    memo=set();counts={'data_containers':0,'text_values_or_keys':0,'workspace_path_like':0,'tmp_path_like':0,'home_agent_path_like':0};paths=[]
    def walk(v,p):
        if isinstance(v,(dict,list,tuple)):
            if id(v)in memo:return
            memo.add(id(v));counts['data_containers']+=1
            if isinstance(v,dict):
                for k,x in v.items():walk(k,p+['<key>']);walk(x,p+[str(k)[:80]])
            else:
                for i,x in enumerate(v):walk(x,p+[i])
        elif isinstance(v,str):
            counts['text_values_or_keys']+=1
            for key,needle in [('workspace_path_like','/workspace/'),('tmp_path_like','/tmp/'),('home_agent_path_like','/home/agent/')]:
                if needle in v:counts[key]+=1;paths.append({'key':key,'logical_path':p,'value_sha256':sha(v.encode())})
    walk(obj,[])
    rec=obj['language_memory_records'];require(len(rec)==12 and all(r['source'].startswith('p93/checkpoint/observed/')for r in rec),'only declared experimental training records')
    return {'scope':'data-only generated disposable native checkpoint string scan; source is public archive prompts plus explicit synthetic teacher labels; not a user checkpoint; raw file not published',
        'counts':counts,'path_like_value_receipts':paths,'observed_training_record_count':len(rec),'legacy_file_sha':file_sha(path)}


def seal(capture,restored,out):
    raw=Path(restored)/'results.json';data=json.loads(raw.read_text());a=data['source_metadata']['native_owner']
    require(data['production_transport_owner_parity'] and data['exact_runtime_transport_owner_parity'],'transport owner equality')
    for key in ('canonical','compact'):
        p=data['restore_checks'][key];q=data['restore_checks'][key+'_exact_runtime'];require(not p['strict_original_owner_equal'] and q['strict_original_owner_equal'],'stock vs exact owner scope')
        require(p['full_vocab_score_panel_equal'] and q['full_vocab_score_panel_equal'] and p['actual']['provenance']==q['actual']['provenance']==a['provenance'],'exact native score and UTC provenance')
        require(len(p['differences'])==2 and q['differences']==[],'complete typed diff scope')
        paths={z['path'][-1]for z in p['differences']};require(paths=={"'chemistry_actuation_enabled'","'loaded_checkpoint_path'"},'two exact native loader extras')
        d=next(x for x in p['differences']if x['path'][-1]=="'loaded_checkpoint_path'");v=d['restored'];require(type(v)is str and Path(v).name=='restore_target.pt','same actual destination metadata')
        d['restored']={'display':'generated restore_target.pt path retained in private raw receipt','exact_value_sha256':sha(v.encode()),'exact_typed_value_sha256':data_sha256(v)}
    data['raw_complete_result_sha256']=file_sha(raw)
    data['display_scope']='Only actual generated local path display in two diff rows pseudonymized by exact value hash; all strict full owner/root hashes computed from unmodified complete native trees; no timestamp omission/canonicalization or changed strict policy.'
    data['capture_metrics']=json.loads((capture/'capture_metrics.json').read_text())
    data['generated_checkpoint_scan']=scan_generated_checkpoint(capture/'native_legacy.pt')
    out.write_bytes(gzip.compress((json.dumps(data,sort_keys=True,indent=2,ensure_ascii=False)+'\n').encode(),compresslevel=9,mtime=0))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('restored',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();seal(a.capture,a.restored,a.out)
