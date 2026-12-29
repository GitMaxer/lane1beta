"""Detached input-only refinement after fixed V673 protocol; no live activation."""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ziwago.app.tokenizer import _init_bpe_worker,_worker_bpe_state,_bpe_encode_piece,_GPT2_PAT
from tools.probes.native_full_vocab_retention import LOCAL_ASSET_SHA
from tools.probes.deep_research.native_context_slot_transport import fit_context_slot,locate,shadow_context_veto,shadow_bpe_context_veto
from verify_results import decoder

PROMPTS=(
('single_lower','Check atomic number 53?'),('single_element','Report element 59.'),
('double_lower','For element 41, report atomic number 53.'),('capital_first','Element 41? Check atomic number 53?'),
('capital_second','For element 41? Atomic number 53?'),('same_identity','For element 41, report atomic number 41.'),
('same_identity_capital','Element 41? Check atomic number 41?'),('substring','An elementary question: atomic number 53?'),
('shadow_only','Atomic number 53?'),('unrelated','Please discuss elementary numerology.'),
('prior_false_veto','We use the word element; check atomic number 53?'),
('new_input_one_live','Give the name of the element with atomic number 61.'),
('new_input_two_live','For element 71, compare Atomic number 73.'),
('new_input_capital_single','Which Atomic number 71?'))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--result',type=Path,required=True);a=p.parse_args();d=json.loads(a.result.read_text());cal=d['evidence_study']['calibration']
 for n,sha in LOCAL_ASSET_SHA.items():
  if hashlib.sha256((a.assets/n).read_bytes()).hexdigest()!=sha:raise ValueError('asset mismatch')
 decode=decoder(a.assets/'vocab.json');model=fit_context_slot(cal['calibration_token_rows'],decode,cal['model']['reference_slot']);_init_bpe_worker(str(a.assets/'vocab.json'),str(a.assets/'merges.txt'));vocab,merges,cache=_worker_bpe_state()
 def encode(prompt):return [i for piece in _GPT2_PAT.findall(' '+prompt.strip()) for i in _bpe_encode_piece(piece,vocab,merges,cache)]
 rows=[]
 for k,p in PROMPTS:
  ids=encode(p);j,status,n=locate(ids,model,decode);old=shadow_context_veto(p,model,decode,j);new=shadow_bpe_context_veto(p,model,encode,decode,j)
  rows.append(dict(key=k,prompt=p,exact_status=status,exact_position=j,selected_text=decode(ids[j]) if j is not None else None,old=old,new=new))
 print(json.dumps(dict(input_only=True,native_activation=False,rows=rows),indent=2))
