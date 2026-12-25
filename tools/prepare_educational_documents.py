#!/usr/bin/env python3
"""Build a native long-form corpus from pinned CC-BY source metadata.

Book families must have a successful sampled primary page attribution audit.
Other pages retain per-page publisher metadata only, not independent legal
clearance. Corpus stays local; explicit provenance travels with every page.
No model-generated answers, role labels, private input, or training.
"""
from pathlib import Path
import argparse,collections,gzip,hashlib,json,re,sys,unicodedata
from urllib.parse import urlsplit
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.prepare_trace_corpus import native_codec
from ziwago.cognition.language.trace_corpus import compile_records,save_compiled
from ziwago.cognition.language.sll_corpus import EOS_ID,VOCAB_SIZE

LICENSE='Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/'
def sha(s):return hashlib.sha256(s.encode('utf-8')).hexdigest()
def norm(s):return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
def file_sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stratified_family_splits(family_domains):
 # Deterministic book-disjoint split with subject coverage, when possible.
 by_domain=collections.defaultdict(list)
 for family,domain in family_domains.items():by_domain[domain].append(family)
 result={}
 for domain,families in sorted(by_domain.items()):
  f=sorted(families,key=lambda x:sha('wave15-book-split:'+x));n=len(f)
  each=max(1,int(n*.1)) if n>=3 else 0
  for i,key in enumerate(f):
   result[key]='reserve' if i<each else 'dev' if i<2*each or (n==2 and i==0) else 'train'
 return result
def eligible(r):
 m=r['metadata'];u=m.get('url','');text=r['text']
 if m.get('license')!=LICENSE or not all(isinstance(m.get(x),str) and m[x].strip() for x in ('author','book_url','url','title')):return False
 if 'med.libretexts' in u or 'espanol.libretexts' in u:return False
 words=re.findall(r'\b[A-Za-z]{2,}\b',text)
 if not 250<=len(words)<=4000 or len(words)/max(1,len(text.split()))<.65 or text.count('|')>20 or text.count('\\')>120:return False
 if re.search(r'(?im)^(copyright|all rights reserved|used with permission|reprinted with permission|image credits|references and notes)',text):return False
 return True
def paragraphs(text):
 return [p.strip() for p in text.splitlines() if p.strip()]
def significant_hashes(text):
 return {sha(norm(p)) for p in paragraphs(text) if len(p.split())>=45}
def read_sources(source,receipt,audit):
 if file_sha(source)!=receipt['sha256'] or source.stat().st_size!=receipt['bytes']:raise ValueError('Pinned source archive mismatch')
 passed={a['book_url']:a for a in audit if a['status']=='page_cc_by_4_confirmed' and a.get('http_status')==200}
 counts=collections.Counter();docs=[];family_domains={}
 with gzip.open(source,'rt',encoding='utf-8') as f:
  for i,line in enumerate(f,1):
   counts['examined']+=1;r=json.loads(line);m=r['metadata']
   if not eligible(r):continue
   counts['metadata_and_text_qualified']+=1
   if m['book_url'] not in passed:continue
   counts['sample_audited_book_qualified']+=1
   text=r['text'].strip(); family=m['book_url'];hash_=sha(norm(text))
   domain=urlsplit(m['url']).hostname.split('.')[0]
   if family_domains.setdefault(family,domain)!=domain:raise ValueError('Book family domain differs')
   docs.append((family,hash_,i,r,passed[family]))
 split_of=stratified_family_splits(family_domains)
 docs=[(split_of[d[0]],*d) for d in docs]
 # Reserve then dev first, book-level isolation; conservative cross-book
 # exact duplicate / shared long paragraph exclusion across all splits.
 docs.sort(key=lambda d:({'reserve':0,'dev':1,'train':2}[d[0]],d[1],d[2]))
 seen=set();para_owner={};selected=[]
 for split,family,h,i,r,a in docs:
  if h in seen:counts['whole_exact_duplicate_excluded']+=1;continue
  ph=significant_hashes(r['text'])
  if any(k in para_owner and para_owner[k]!=split for k in ph):
   counts['cross_split_exact_long_paragraph_excluded']+=1;continue
  seen.add(h)
  for k in ph:para_owner[k]=split
  selected.append((split,family,h,i,r,a))
 return selected,counts


def build(source,receipt,audit,codec,tokenizer_sha,out,*,max_tokens_per_page=8192,max_examples_per_page=2):
 out=Path(out);out.mkdir(parents=True,exist_ok=False)
 docs,counts=read_sources(source,receipt,audit)
 shards={};trace_rows=[];trace_prompt=set();trace_text_owner={};domain_stats=collections.Counter();token_sets=collections.defaultdict(set)
 for split,name in [('reserve','reserve'),('dev','heldout'),('train','train')]:
  selected=[d for d in docs if d[0]==split]; tokens=documents=0;families=set();tp=out/f'{name}.u16';op=out/f'{name}.offsets.u64';prov=out/f'{split}.documents.jsonl'
  with tp.open('xb') as tf,op.open('xb') as of,prov.open('x',encoding='utf-8') as pf:
   of.write(bytes(8))
   for _,family,doc_hash,line,r,audit_row in selected:
    m=r['metadata'];text=r['text'].strip();ids=codec(text)
    if not ids or len(ids)+1>max_tokens_per_page or EOS_ID in ids or any(not 0<=i<VOCAB_SIZE for i in ids):
     counts['native_token_length_or_id_excluded']+=1;continue
    token_hash=hashlib.sha256(np.asarray(ids,dtype='<u2').tobytes()).hexdigest()
    if any(token_hash in values for values in token_sets.values()):
     counts['native_exact_token_duplicate_excluded']+=1;continue
    token_sets[split].add(token_hash)
    raw=np.asarray([*ids,EOS_ID],dtype='<u2').tobytes();tf.write(raw)
    start=tokens;tokens+=len(ids)+1;documents+=1;of.write(tokens.to_bytes(8,'little'))
    famid='libretexts-book:'+sha(family);docid='libretexts-page:'+sha(m['url'])
    families.add(famid);domain=urlsplit(m['url']).hostname.split('.')[0];domain_stats[(split,domain)]+=len(ids)
    row={'id':docid,'family_id':famid,'split':split,'source':receipt['repo'],'revision':receipt['revision'],'source_line':line,
         'author':m['author'],'title':m['title'],'url':m['url'],'book_url':family,'license':'CC-BY-4.0','license_url':'https://creativecommons.org/licenses/by/4.0/',
         'source_publisher_provenance':m.get('provenance'),'sampled_book_license_audit_url':audit_row['url'],
         'license_evidence':'page_specific_primary' if m['url']==audit_row['url'] else 'publisher_page_metadata_plus_book_sample',
         'text_sha256':sha(text),'normalized_document_sha256':doc_hash,'native_token_sha256':token_hash,'start_token':start,'end_token':tokens,
         'text':text}
    pf.write(json.dumps(row,ensure_ascii=False)+'\n')
    # Deterministic contiguous paragraph continuation. Source text and target
    # are actual adjacent human-authored paragraphs (not inferred facts).
    # Complete explicit task ends at a paragraph boundary; arbitrary long
    # passages are not truncated and no semantic role label is fabricated.
    ps=paragraphs(text);pairs=[]
    for i in range(1,len(ps)):
     x,y=ps[i-1:i+1]
     if not (45<=len(x.split())<=240 and 22<=len(y.split())<=160) or not re.search(r'[.!?][”"\']?$',y):continue
     if x.count('\\')>6 or y.count('\\')>6:continue
     key=sha(norm(x));target=sha(norm(y));pairkey=(key,target)
     pairs.append((sha(docid+str(i)),i,x,y,key,target))
    for _,i,x,y,key,target in sorted(pairs)[:max_examples_per_page]:
     if key in trace_prompt or (key in trace_text_owner and trace_text_owner[key]!=split) or (target in trace_text_owner and trace_text_owner[target]!=split):
      counts['continuation_duplicate_excluded']+=1;continue
     query='Continue this source passage with the next complete paragraph.'
     if len(codec(x+'\n'+query))+len(codec(y))+1>1024:continue
     trace_prompt.add(key);trace_text_owner[key]=trace_text_owner[target]=split
     trace_rows.append({'family_id':famid,'scene_id':docid+':'+str(i),'source':receipt['repo'],
                       'source_revision':receipt['revision'],'source_document_id':docid,'license':'CC-BY-4.0',
                       'annotation_source':'derived_contiguous_source_paragraphs','text':x,'query':query,'response':y,
                       'predicates':[],'variant':'next_complete_paragraph','split':split})
  if not documents:raise ValueError('Empty document split: '+split)
  shards[name]={'tokens':tokens,'documents':documents,'families':len(families),'scored_positions':tokens-documents,
                'token_file':tp.name,'offset_file':op.name,'token_sha256':file_sha(tp),'offset_sha256':file_sha(op),
                'provenance_file':prov.name,'provenance_sha256':file_sha(prov)}
 manifest={'format':'ziwago.sll-document-corpus.v1','vocab_size':VOCAB_SIZE,'eos_token_id':EOS_ID,'tokenizer_sha256':tokenizer_sha,
           'split_policy':'stratified hash by book URL within subject, reserve then dev then train; exact normalized document/native-token and shared long paragraph cross-split exclusion',
           'license_status':'source-declared CC BY4 per page plus sampled primary book provenance; recheck rights before distribution or training',
           'semantic_dedup_claimed':False,'source_receipt':receipt,'filter_counts':dict(counts),
           'domain_scored_positions':{f'{s}/{d}':n for (s,d),n in domain_stats.items()},**shards}
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
 # Compiled continuation corpus uses actual native BPE and strict component unions.
 if trace_rows:
  traces=compile_records(trace_rows,codec,tokenizer_sha256=tokenizer_sha,max_tokens=1024)
  save_compiled(traces,out/'continuation_trace')
  manifest['continuation_trace']=traces.manifest
  (out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
 return manifest


def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ('source','receipt','audit','vocab','merges','out'):p.add_argument('--'+name,required=True,type=Path)
 p.add_argument('--tokenizer-sha256',required=True)
 a=p.parse_args()
 receipt=json.loads(a.receipt.read_text());audit=[json.loads(line) for line in a.audit.read_text().splitlines()]
 m=build(a.source,receipt,audit,native_codec(a.vocab,a.merges,a.tokenizer_sha256),a.tokenizer_sha256,a.out)
 print(json.dumps(m,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
