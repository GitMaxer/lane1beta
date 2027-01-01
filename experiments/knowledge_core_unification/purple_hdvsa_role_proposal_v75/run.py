import argparse,collections,gzip,hashlib,json
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.app.tokenizer import _init_bpe_worker,_worker_bpe_state,_GPT2_PAT,_bpe_encode_piece,_GPT2_BYTE_DECODER
from model import *

PIN='218071e21e0f1b307dab67011cd00fcd25d23bccb6a716b6e40b2c82f8ed8b6a'
ACT=(5679,11864,17555);PASS=(3940,8672,17455) # evaluator only, unknown family excluded at fit
VALID={'exact','equivalent','role_swap_active','role_swap_passive','replacement'}
class Tok:
    def __init__(self,assets):
        _init_bpe_worker(str(assets/'vocab.json'),str(assets/'merges.txt'))
        self.v,self.m,self.c=_worker_bpe_state();self.reverse={v:k for k,v in self.v.items()}
    def ids(self,text):
        return tuple(i for p in _GPT2_PAT.findall(' '+text) for i in _bpe_encode_piece(p,self.v,self.m,self.c))
    def raw(self,ids):
        return b''.join(bytes(_GPT2_BYTE_DECODER[c] for c in self.reverse[t]) for t in ids)

def fh(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def evaluator(ids,family):
    # Separate held structured truth derived from the archive's explicit source
    # grammar and known declared family. Not passed into proposal functions.
    ids=tuple(ids)
    if ACT[family] in ids:
        i=ids.index(ACT[family]);req(ids[i+1]==262,'active evaluator')
        return dict(AGENT=ids[1:i],RECIPIENT=ids[i+2:-1])
    i=ids.index(318);req(ids[i:i+4]==(318,PASS[family],416,262),'passive evaluator')
    return dict(AGENT=ids[i+4:-1],RECIPIENT=ids[1:i])
def source_examples(calibration,grammar):
    fit=[];cal=[];seen=set();fitn=set();caln=set();known=set()
    for family in (0,1):
        maps=calibration['maps'][family]
        active_map=next(x for x in maps if len(x['source'])==6)
        passive_map=next(x for x in maps if len(x['source'])==8)
        req(active_map['slots']==[1,0] and passive_map['slots']==[1,0],'observed source slot transport')
        for i,(a,p) in enumerate(calibration['pairs'][family]):
            a,p=grammar.detect(a),grammar.detect(p)
            req(a and p and a.voice=='active' and p.voice=='passive','known source syntax')
            req(a.spans==p.spans[::-1],'independent source observed active/passive swap')
            labels_a=('AGENT','RECIPIENT') # explicitly supplied active orientation
            labels_p=tuple(labels_a[j] for j in active_map['slots'])
            for f,labels in ((a,labels_a),(p,labels_p)):
                req(f.ids not in seen,'dedup seed repeated examples')
                seen.add(f.ids)
                if i<2:fit.append((f,labels));fitn.update(f.spans);known.add((f.voice,f.verb))
                else:cal.append((f,labels));caln.update(f.spans)
    req(fitn.isdisjoint(caln) and len(fit)==8 and len(cal)==4,'whole noun split')
    return fit,cal,fitn|caln,known

def run(archive,assets):
    import ziwago.core.sdr as smod,ziwago.app.tokenizer as tokmod
    pins={archive:PIN,smod.__file__:'d34cfa74c7dd890925ec986fa1062536d20560cd510e5dbaf93abba725b3707b',
          tokmod.__file__:'5742f08bdb8710b0d653e59f0325aae8de1bb200006b03921b573eefe09e8137',
          assets/'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783',
          assets/'merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
    req(all(fh(p)==h for p,h in pins.items()),'source/assets')
    torch.set_num_threads(1);tok=Tok(assets);raw=json.load(gzip.open(archive))
    cals=raw['calibration'];req(cals[0]['pairs']==cals[1]['pairs'] and cals[0]['maps']==cals[1]['maps'],'two seeds duplicate source data, count once')
    observed=[]
    for fam in (0,1):
        maps=cals[0]['maps'][fam];a=next(m for m in maps if len(m['source'])==6);observed.append((a['source'],a['destination']))
    # Explicit safety grammar restriction fixed before held set, not learned semantics.
    forbidden=set(t for word in ('and','or','not',',',';','!','?','actually','Actually','then','but') for t in tok.ids(word))
    grammar=Grammar(observed,forbidden)
    fit,cal,fitwords,known=source_examples(cals[0],grammar)
    for f,_ in fit+cal:
        text=tok.raw(f.ids).decode()
        req(text.startswith(' ') and tok.ids(text[1:])==f.ids,'fit/cal source token reversibility')
    raw_verified=sum(len(r['raw_guard']['rows']) for r in raw['results'])
    # Unique full source ID records, not repeated seed, arrival order or paired case denominators.
    examples={};pairs={}
    for x in raw['results']:
        f=x['family'];rows=x['raw_guard']['rows'];rec=[]
        for z in rows:
            text=z['text'];ids=tuple(z['ids'])
            req(tok.ids(text)==ids and tok.raw(ids)==b' '+text.encode(),'archived actual native BPE source exact')
            rec.append(ids)
        if x['kind'] in VALID:
            for ids in rec:
                truth=evaluator(ids,f);req(all(span not in fitwords for span in truth.values()),'no full noun overlap with fit/cal')
                kind='known_held_nouns' if f<2 else 'held_entire_verb_family'
                key=(kind,ids)
                if key in examples:req(examples[key]==truth,'conflicting held truth')
                examples[key]=truth
            if x['kind'] in ('equivalent','role_swap_active','role_swap_passive','replacement'):
                # Reverse-arrival duplicate pairs do not inflate counts.
                pairkey=(f,x['kind'],tuple(sorted(rec)))
                pairs[pairkey]=tuple(sorted(rec))
        else:
            # First or second is the alternate, depending on archive arrival reversal.
            ids=rec[0 if x['reverse'] else 1]
            examples[(x['kind'],ids)]=None
    # Explicitly held unsupported structures: source text and no evaluator roles.
    for text in ('The doctor or nurse follows the pilot.','The doctor follows the pilot and the nurse.',
                 'The doctor follows.','The doctor follows the pilot','The doctor follows the pilot. The nurse does too.',
                 'The doctor follows the pilot; no, the nurse.','The doctor not follows the pilot.',
                 'The doctor follows the.'):
        examples[('synthetic_ambiguous_incomplete_conflict',tok.ids(text))]=None
    counters=collections.Counter();records=[];cal_results=[]
    for seed in (71,72):
        enc=CompositionalVSABPEEncoder(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=seed)
        pins_before=(hashlib.sha256(enc.base_active_bins.numpy().tobytes()).hexdigest(),hashlib.sha256(enc.w_proj.numpy().tobytes()).hexdigest())
        structural=RoleHDC(enc,grammar,seed,'structural');lexical=RoleHDC(enc,grammar,seed,'lexical');shuffled=RoleHDC(enc,grammar,seed,'structural');coherent_wrong=RoleHDC(enc,grammar,seed,'structural')
        for m in (structural,lexical):m.fit(fit)
        shuffled.fit(fit,shuffle=True)
        inverted_fit=[(f,tuple(ROLES[1-ROLES.index(r)] for r in labels)) for f,labels in fit]
        inverted_cal=[(f,tuple(ROLES[1-ROLES.index(r)] for r in labels)) for f,labels in cal]
        coherent_wrong.fit(inverted_fit)
        cal_results.append(dict(seed=seed,model='coherent_wrong',**coherent_wrong.calibrate(inverted_cal)))
        for name,m in [('structural',structural),('lexical',lexical),('shuffled',shuffled)]:
            cal_results.append(dict(seed=seed,model=name,**m.calibrate(cal)))
        orient={}
        for f,labels in fit:
            req(f.voice not in orient or orient[f.voice]==labels,'conflicting source orientation')
            orient[f.voice]=labels
        predictions={}
        def propose(ids,mode):
            frame=grammar.detect(ids)
            if frame is None:return None
            strict=mode!='structural_relaxed_unknown'
            if strict and (frame.voice,frame.verb) not in known:return None
            if mode=='grammar':
                return {r:frame.spans[j] for j,r in enumerate(orient[frame.voice])}
            if mode=='first_slot':
                return dict(AGENT=frame.spans[0],RECIPIENT=frame.spans[1])
            if mode=='random_direction':
                flip=hashlib.sha256(json.dumps([seed,ids]).encode()).digest()[0]&1
                return dict(AGENT=frame.spans[flip],RECIPIENT=frame.spans[1-flip])
            return {'structural':structural,'lexical':lexical,'shuffled':shuffled,'coherent_wrong':coherent_wrong,'structural_relaxed_unknown':structural}[mode].propose(frame)
        modes=('grammar','first_slot','random_direction','structural','lexical','shuffled','coherent_wrong','structural_relaxed_unknown')
        for (kind,ids),truth in sorted(examples.items()):
            for mode in modes:
                pr=propose(ids,mode);predictions[(mode,ids)]=pr;k=kind+'_'+mode
                counters[k+'_cases']+=1
                if pr is None:counters[k+'_abstained']+=1
                elif truth is None:counters[k+'_unsupported_proposal']+=1
                elif pr==truth:counters[k+'_correct']+=1
                else:counters[k+'_wrong']+=1
                # Record only source IDs, not teacher or answer; role truth is evaluator annotation.
                records.append(dict(seed=seed,kind=kind,mode=mode,ids=ids,proposal=pr,observed_role_evaluation=truth))
        for (family,kind,_),pair in pairs.items():
            for mode in modes:
                a,b=(predictions[(mode,i)] for i in pair)
                tag=('known' if family<2 else 'unseen')+'_'+kind+'_'+mode
                counters[tag+'_pairs']+=1
                if a is None or b is None:continue
                counters[tag+'_both_proposed']+=1
                ta,tb=[evaluator(i,family) for i in pair]
                counters[tag+'_both_roles_correct']+=int((a,b)==(ta,tb))
                if kind=='equivalent':counters[tag+'_orientation_preserved']+=int(a==b)
                elif kind.startswith('role_swap'):counters[tag+'_orientation_reversed']+=int(a['AGENT']==b['RECIPIENT'] and a['RECIPIENT']==b['AGENT'])
        req(pins_before==(hashlib.sha256(enc.base_active_bins.numpy().tobytes()).hexdigest(),hashlib.sha256(enc.w_proj.numpy().tobytes()).hexdigest()),'encoder static tables mutated')
        counters['encoder_static_tables_exact']+=1
    for k,v in {'known_held_nouns_grammar_correct':100,'known_held_nouns_structural_correct':100,
                'known_held_nouns_coherent_wrong_wrong':100,'known_held_nouns_lexical_correct':56,
                'known_held_nouns_lexical_abstained':44,'held_entire_verb_family_structural_abstained':50,
                'held_entire_verb_family_structural_relaxed_unknown_correct':50,'unknown_predicate_structural_abstained':30,
                'unknown_predicate_structural_relaxed_unknown_unsupported_proposal':30,
                'known_equivalent_structural_both_roles_correct':20,'known_equivalent_coherent_wrong_orientation_preserved':20,
                'encoder_static_tables_exact':2}.items():
        req(counters[k]==v,'changed qualification '+k)
    return dict(archive_raw_source_receipts_verified=raw_verified,scope='source-only structural role proposal from actual native BPE archive, no execution/authority, known grammar and supplied fit orientation',torch=torch.__version__,fit_frames=len(fit),cal_frames=len(cal),known_voice_verb=sorted(known),unique_examples=collections.Counter(kind for kind,_ in examples),unique_pairs=collections.Counter(kind for _,kind,_ in pairs),calibration=cal_results,counts=dict(counters),predictions=records)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('assets',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.archive,a.assets),indent=2,sort_keys=True)+'\n')
