"""Actual qualified Wave15 train replay using explicit fresh-data preparation."""
import argparse,json,copy
from pathlib import Path
import torch
import credit_probe
from control import WORDS,PROMPTS
from actual import probe
from layout import raw,exact
from span_receipt import prepare_complete_pair
from probe import clock,sha,PIN
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
from ziwago.app.data import TokenizedDialogPair

def run(a,seed,arm):
    # Capture actual loaded vocabulary from native setup before the trainer
    # creates any pair; don't modify core.encode_text or public inference.
    core_holder={};native_setup=credit_probe.setup;native_pair=credit_probe.TokenizedDialogPair;preparations=[];cases={}
    def setup_hook(a,seed):
        o,c=native_setup(a,seed);core_holder['core']=c;v=c._id_to_token_raw;inv={raw(v,[i]):i for i in v if i!=c.eos_token_id}
        for word in WORDS[seed]:
            b=(' '+word).encode();can=c.encode_text(word);assert raw(v,can)==b and len(can)==1
            splits=[(n,[inv[b[:n]],inv[b[n:]]]) for n in range(1,len(b)) if b[:n] in inv and b[n:] in inv]
            alt=splits[-1][1] if splits else [inv[bytes([x])] for x in b];assert alt!=can and raw(v,alt)==b
            cases[can[0]]=dict(word=word,canonical=can,alternative=alt,bytes_hex=b.hex())
        if arm=='raw_shared_suffix':
            strings=[bytes.fromhex(x['bytes_hex']) for x in cases.values()]
            widths=[n for n in range(1,min(map(len,strings))) if len({b[-n:] for b in strings})==1 and all(b[:-n] in inv and b[-n:] in inv for b in strings)]
            if widths:
                n=max(widths)
                for case,b in zip(cases.values(),strings):case['alternative']=[inv[b[:-n]],inv[b[-n:]]];case['common_suffix_hex']=b[-n:].hex()
        return o,c
    def pair_hook(tag,source,response,*args,**kw):
        c=core_holder['core'];v=c._id_to_token_raw;assert len(response)==1 and response[0] in cases;case=cases[response[0]]
        pair=native_pair(tag,source,list(case['alternative']),*args,**kw)
        if arm=='prepared':
            new,receipt=prepare_complete_pair(v,pair,c.eos_token_id,bytes.fromhex(case['bytes_hex']),fresh_dataset=True)
            assert new.response_ids==response and pair.response_ids==case['alternative'] and new.stimulus_ids==source
            preparations.append(receipt);return new
        preparations.append(dict(source_dataset=tag,source_ids=list(source),old_ids=response,new_ids=pair.response_ids,byte_sha256=None,complete_new_record=True));return pair
    credit_probe.setup=setup_hook;credit_probe.TokenizedDialogPair=pair_hook
    try:o,c,result=credit_probe.run(a,seed,return_core=True)
    finally:credit_probe.setup=native_setup;credit_probe.TokenizedDialogPair=native_pair
    archive=a.prior/f'credit_{seed}_restore.json'
    expected=json.loads(archive.read_text())['result'] if archive.exists() else {}
    normalized=json.loads(json.dumps(result,ensure_ascii=False,allow_nan=False))
    replay=dict(equal_fields={k:expected.get(k)==v for k,v in normalized.items()},identical=normalized==expected)
    print('replay',seed,arm,replay,flush=True)
    if arm=='prepared' and not replay['identical']:
        (a.dir/f'prepared_diff_{seed}.json').write_text(json.dumps(dict(expected=expected,observed=normalized),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
        raise AssertionError('normalized archive replay differs')
    free=[]
    for i,word in enumerate(WORDS[seed]):
        case=cases[c.encode_text(word)[0]];chosen=case['alternative'] if arm!='prepared' else case['canonical']
        for hist in ((),('outside weather',),('unrelated note','ambient silence','quiet background')):
            # Give both arms enough budget for the longer observed alternative, not a canonical-only max.
            q=probe(o,c,PROMPTS[seed][i],chosen+[c.eos_token_id],hist,False,max_tokens=len(case['alternative'])+3);free.append(q)
            print('qualified',seed,arm,word,hist,q['decisions'],q['complete'],flush=True)
    return dict(seed=seed,arm=arm,cases=list(cases.values()),preparations=preparations,baseline=result,replay=replay,free=free,training_ticks=result['training_ticks'],physical_ticks=result['physical_ticks']+sum(x['ticks'] for x in free),sll=result['sll'],verified_owners=result['verified_owners'],public_calls=result['public_calls']+len(free),teacher_calls=0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--arm',choices=['prepared','raw_alt','raw_shared_suffix'],required=True);a=p.parse_args();a.alpha=1.;a.restore_current=True;torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if a.seed in (192,193,194):
        words={192:('east','west'),193:('light','right'),194:('water','later')}[a.seed];WORDS[a.seed]=words;PROMPTS[a.seed]=tuple('emit ordered literal '+w for w in words)
    r=run(a,a.seed,a.arm);(a.dir/f'qualified_{a.seed}_{a.arm}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
