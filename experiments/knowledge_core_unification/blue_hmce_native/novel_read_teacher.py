"""G12N hidden arbitrary native teaching labels; never imported by carrier/parser/bridge."""
from novel_read_source import NAMES,ROLES,cohort,parse,req
LABELS={'A':('copper','bronze','ivory','pearl'),'B':('hammer','candle','piano','helmet')}
LABEL_IDS={'A':(15317,22101,32630,43836),'B':(15554,26839,19132,14335)}

def response(s):
    f=parse(s.raw);req(f is not None,'exact teacher source only in training/evaluation');name=f.selected[1]
    if name not in NAMES:return None
    i=NAMES.index(name);j=(i+(2 if f.asked=='recipient'else 0))%4
    ans=LABELS[s.phase][j];req(ans.encode()not in s.raw.lower(),'hidden arbitrary response absent source');return ans

def rows(sources):
    return [dict(key=s.source_id,prompt=s.prompt,response=response(s),split=s.split,phase=s.phase,template=s.template,cohort=cohort(s),raw_sha=s.digest)for s in sources]

def schedule(rows,phase,wave):
    req(wave in (1,2,3)and phase in LABELS,'fixed native phase dose');r=[x for x in rows if x['phase']==phase and x['split']=='train'];req(len(r)==32,'32 distinct FIT/CAL native train sources per facet')
    # Coprime stride gives each source once in each wave, 96 per facet.
    z=[r[(i*5+7*wave)%32]for i in range(32)];req(len({x['key']for x in z})==32,'balanced exact native chronology');return z
