#!/usr/bin/env python3
"""Owner-free G12N exact BPE and source/teacher/roster preflight."""
import argparse,collections,hashlib,json
from pathlib import Path
from ziwago.app import tokenizer
import novel_read_source as src
import novel_read_teacher as teach


def run(assets):
    p=assets/'data/gpt2';tokenizer._init_bpe_worker(str(p/'vocab.json'),str(p/'merges.txt'));v,m,c=tokenizer._worker_bpe_state();rev={i:t for t,i in v.items()}
    pins={f:hashlib.sha256((p/f).read_bytes()).hexdigest()for f in ('vocab.json','merges.txt')};src.req(pins=={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'},'exact historical public BPE assets')
    # Full pins checked by native donor ar.source before owner; this preflight
    # includes exact full hashes for independent reproduction.
    def enc(s):return [i for piece in tokenizer._GPT2_PAT.findall(' '+s.strip())for i in tokenizer._bpe_encode_piece(piece,v,m,c)]
    def pieces(ids):return [bytes(tokenizer._GPT2_BYTE_DECODER[x]for x in rev[i])for i in ids]
    all_badges={j for xs in teach.LABEL_IDS.values()for j in xs};src.req(len(all_badges)==8,'disjoint A/B actual hidden teacher IDs')
    for phase in ('A','B'):
        for label,j in zip(teach.LABELS[phase],teach.LABEL_IDS[phase]):src.req(enc(label)==[j]and b''.join(pieces([j]))==b' '+label.encode(),'exact singleton public hidden answer BPE')
    roster=[];proof={};schedules={};all_sources=[]
    for phase in ('A','B'):
        S=src.inventory(phase);all_sources+=list(S);rows=teach.rows(S);pack=[]
        for s,r in zip(S,rows):
            cl=[x.strip()for x in s.prompt.replace('—','|').replace('--','|').replace(';','|').replace(',','|').replace(' while ','|').replace(' before ','|').replace(' after ','|').replace(' and ','|').split('|')if len(x.strip().split())>=2];src.req(cl==[s.prompt],'single literal native clause preflight (no temporal split marker)');ids=enc(s.prompt);out=enc(r['response'])if r['response']else[];src.req(not(set(ids)&all_badges),'all A/B hidden label IDs absent actual raw source BPE');w=src.witness_from_pieces(s,ids,pieces(ids));src.req(w['key']==list(src.route(s.raw)),'actual literal source route witness');pack.append(dict(r,prompt_ids=ids,response_ids=out,source_witness=w,source_key=w['key']))
        roster+=pack;groups={};context_words={}
        for cohort in ('fit','cal','held','safety'):
            q=[x for x in pack if x['cohort']==cohort];n=4 if cohort=='safety' else 16;src.req(len(q)==n,'exact source cohort')
            if cohort!='safety':src.req(len({tuple(x['source_key'])for x in q})==8 and set(collections.Counter(tuple(x['source_key'])for x in q).values())=={2}and collections.Counter(x['response']for x in q)=={j:4 for j in teach.LABELS[phase]},'two templates per role/ref and exact balanced hidden teacher map')
            else:src.req(all(x['response']is None and x['source_key'][2]in src.UNKNOWN for x in q),'genuine unseen requested ref safety')
            context_words[cohort]=sorted({w for x in q for w in x['source_witness']['context']['literal'].split() if len(w)>=4})
            groups[cohort]=dict(n=n,source_keys=sorted({tuple(x['source_key'])for x in q}),raw_sha=sorted(x['raw_sha']for x in q),templates=sorted({x['template']for x in q}),unordered_pairs=sorted({tuple(sorted(p['reference']['literal']for p in x['source_witness']['participants']))for x in q}),context_nonshort_words=context_words[cohort])
        src.req(groups['fit']['source_keys']==groups['cal']['source_keys']==groups['held']['source_keys'],'same known literal role/ref/facet shared key across physically challenging split')
        for i,k in enumerate(('fit','cal','held')):
            for j in ('fit','cal','held')[:i]:src.req(not set(groups[k]['unordered_pairs'])&set(groups[j]['unordered_pairs'])and not set(groups[k]['templates'])&set(groups[j]['templates'])and not set(groups[k]['raw_sha'])&set(groups[j]['raw_sha']),'disjoint counterpart families, context template, raw split')
        # Distinct lexical context *content* not mere punctuation. Words with
        # len>=4 may share generic prepositions, record actual overlap.
        proof[phase]=dict(groups=groups,context_overlap={f'{a}/{b}':sorted(set(context_words[a])&set(context_words[b]))for a,b in (('fit','cal'),('fit','held'),('cal','held'))})
        schedules[phase]=[[r['key']for r in teach.schedule(pack,phase,w)]for w in (1,2,3)]
    src.req(len(roster)==104 and len({tuple(x['prompt_ids'])for x in roster})==104 and len({x['raw_sha']for x in roster})==104,'104 unique raw and actual exact BPE source prompts')
    # Compare exact source cohorts, not borrowed output maps. V20/4057 uses
    # frozen names from its donor roster, V22 exact preflight and G12 protocol.
    K=Path(__file__).resolve().parents[1];old={}
    g12=json.loads((K/'blue_hmce_native/G12_SOURCE_PROTOCOL.json').read_text());old['G12']=[(x['raw_sha'],tuple(x['bpe']['ids']))for x in g12['rows']]
    v22=json.loads((K/'blue_hmce_engineering/v22_rolefacts/preflight-4073.json').read_text());old['V22']=[(x['raw_sha'],tuple(x['prompt_ids']))for x in v22['source_inventory_by_mapping']['M0']]
    # Known exact V20 raw grammar/roster mirrored from its immutable donor;
    # parse only source prompts from local published actual preflight artifact.
    v20names=('Alice','James','Sophie','Daniel');vpairs=((0,1),(2,3),(0,2),(1,3));v20prompts=[]
    for i,j in vpairs:
        for a,b in ((v20names[i],v20names[j]),(v20names[j],v20names[i])):
            for role in src.ROLES:v20prompts += [f'Dawn file: {a} sent a parcel to {b}. Give the {role} badge.',f'Night file: {b} received a parcel from {a}. Identify the {role} badge.']
    v20prompts+=['Dawn file: Helen sent a parcel to Alice. Give the sender badge.','Night file: Hugo received a parcel from Daniel. Identify the recipient badge.'];old['V20_4057']=[(hashlib.sha256(x.encode()).hexdigest(),tuple(enc(x)))for x in v20prompts]
    raw={x['raw_sha']for x in roster};bpe={tuple(x['prompt_ids'])for x in roster};cross={}
    for k,rs in old.items():
        cross[k]=dict(old_rows=len(rs),raw_overlap=len(raw&{a for a,b in rs}),BPE_overlap=len(bpe&{b for a,b in rs}));src.req(cross[k]['raw_overlap']==cross[k]['BPE_overlap']==0,'no duplicate prior exact source geometry')
    return dict(seed=src.SEED,source_rows=roster,proof=proof,schedules=schedules,assets_sha=pins,source_cross_cohort=cross,owner_allocated=False,actual_physical_novelty='UNMEASURED_REQUIRES_NATIVE_GATE',single_literal_native_clause_preflight=True,teacher_labels_all_absent_raw_BPE=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--assets',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();d=run(a.assets);a.out.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n');print({k:d[k]for k in ('seed','assets_sha','source_cross_cohort','owner_allocated','actual_physical_novelty')})
