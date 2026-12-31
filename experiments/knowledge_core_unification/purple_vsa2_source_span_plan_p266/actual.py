import argparse,ast,json,unicodedata
from hashlib import sha256
from pathlib import Path
from ziwago.app import tokenizer as t
from .plan import make_plan,verify
# Independent authored lexical/identity cases; no response labels.
VALUES=(('moisture','dry','wet'),('heat','hot','cold'),('level','low','high'),('color','red','tan'),('fluid','gas','oil'),('size','big','tiny'),('shape','arc','box'),('state','on','off'),('direction','up','down'),('answer','yes','no'),('name','Ada','Eve'),('name','Bo','Li'),('code','A7','B9'),('code','X','Y'),('stone','opal','jade'),('stone','obsidian','quartz'),('rare','xylophonic','zygomatic'),('light','dim','lit'),('sign','plus','minus'),('motion','run','sit'))
TEMPLATES=("The recorded {} is {}. Identify the assigned property.","Sample report: {} equals {}. State the observed value.")
MANUAL=(('order','Ada admires Eve. Identify the relation.','Eve admires Ada. Identify the relation.'),('order','Alice follows Bob and Carol. State the roles.','Carol follows Bob and Alice. State the roles.'),('negation','The lamp is bright. Report the status.','The lamp is not bright. Report the status.'),('negation','The panel contains gold. Identify the material.','The panel contains no gold. Identify the material.'),('direction','Move east then north. State the order.','Move north then east. State the order.'),('scope','Not all lamps are bright. Identify the condition.','All lamps are not bright. Identify the condition.'),('negation','There is a red mark. Identify the mark.','There is no red mark. Identify the mark.'),('order','Quartz is before jade. Give the sequence.','Jade is before quartz. Give the sequence.'))
EXTRA=(('ru','Лампа сухая.','Лампа мокрая.'),('ru','Он не пришёл.','Он пришёл.'),('bg','Има знак.','Няма знак.'),('zh','有火。','无火。'),('zh','颜色为红。','颜色为蓝。'),('ja','猫がいる。','犬がいる。'),('ar','هذا جاف.','هذا رطب.'),('ar','لا يوجد ضوء.','يوجد ضوء.'),('he','יש אור.','אין אור.'),('hi','यह सूखा है।','यह गीला है।'),('el','Είναι ξηρό.','Είναι υγρό.'),('de','Es ist nass.','Es ist trocken.'),('es','No es rojo.','Es rojo.'),('unicode','café','cafe\u0301'),('punct','Code A-7.','Code A7.'),('emoji','Status: 🔵','Status: 🔴'),('short','Code A.','Code B.'),('space','  Input.','Input.'))
ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
def run(root):
 files={n:root/'data/gpt2'/n for n in ASSETS};assert all(sha256(p.read_bytes()).hexdigest()==ASSETS[n] for n,p in files.items());pin=sha256(json.dumps(ASSETS,sort_keys=True,separators=(',',':')).encode()).hexdigest();t._init_bpe_worker(str(files['vocab.json']),str(files['merges.txt']));v,m,c=t._worker_bpe_state();it={i:s for s,i in v.items()};split=t._GPT2_PAT.findall;enc=lambda p:t._bpe_encode_piece(p,v,m,c)
 # Extract exact runtime constant without loading an organism.
 tree=ast.parse((root/'ziwago/organism/flat.py').read_text());node=next(x for x in ast.walk(tree) if isinstance(x,ast.AnnAssign) and isinstance(x.target,ast.Name) and x.target.id=='CONTENT_STOP');stop=frozenset(ast.literal_eval(node.value.args[0]));pstrip=" .,!?;:'()[]{}"+chr(34)
 def native_ids(s):return tuple(i for p in split(' '+s.strip() if s.strip() else '') for i in enc(p))
 def decode(i):return bytes(t._GPT2_BYTE_DECODER[ch] for ch in it[i]).decode('utf-8',errors='replace')
 def views(s):
  ids=native_ids(s);p=make_plan(s,pin,split,enc,ids,stop);assert verify(p,s,pin,split,enc,ids,stop);assert b''.join(x.raw for x in p.spans)==p.canonical;assert b''.join(bytes(t._GPT2_BYTE_DECODER[ch] for ch in it[i]) for i in ids)==p.canonical
  def legacy(n):return tuple(i for i in ids if len(decode(i).strip(pstrip))>=n and decode(i).strip(pstrip).lower() not in stop)
  return dict(len4=legacy(4) or ids,len3=legacy(3) or ids,whole_content=p.whole_content or ids,lexical=p.lexical or ids,raw=ids,exact_source=p.input_digest,spans=len(p.spans),digest=p.digest)
 pairs=[(n,t.format(n,a),t.format(n,b)) for n,a,b in VALUES for t in TEMPLATES]+list(MANUAL)+list(EXTRA);assert len(pairs)==66;rows=[]
 for cls,a,b in pairs:
  x,y=views(a),views(b);rows.append(dict(kind=cls,a=a,b=b,views_a=x,views_b=y,distinct={k:x[k]!=y[k] for k in ('len4','len3','whole_content','lexical','raw','exact_source')}))
 return dict(tokenizer=ASSETS,pin=pin,rows=rows,physical_ticks=0,distinct={k:sum(r['distinct'][k] for r in rows) for k in rows[0]['distinct']})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.assets);a.out.write_text(json.dumps(d,ensure_ascii=False,indent=2,sort_keys=True)+'\n');print(d['distinct'])
