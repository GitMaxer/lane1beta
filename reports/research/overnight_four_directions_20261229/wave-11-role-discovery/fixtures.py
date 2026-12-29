# Each family: schema prompt/answer; independent filler observation; held-out frame.
# Labels and answers are controlled structural witnesses, not human semantic ground truth.
FAMILIES=[
 ('ordinary','record mixing amber under pressure','amber','monitor mixing cobalt under pressure','ready','record mixing cobalt under pressure','amber','cobalt'),
 ('prefix','inspect signed contract before review','contract','archive signed contrast before review','ready','inspect signed contrast before review','contract','contrast'),
 ('short','document metal tin near furnace','tin','sample metal zinc near furnace','ready','document metal zinc near furnace','tin','zinc'),
 ('russian','запиши новый мост перед проверкой','мост','заметь новый порт перед проверкой','готово','запиши новый порт перед проверкой','мост','порт'),
 ('cjk','记录 样本 猫 在 笼子','猫','观察 样本 狗 在 笼子','好','记录 样本 狗 在 笼子','猫','狗'),
 ('ambiguity','measure liquid water after heating','water','monitor liquid ether after heating','ready','measure liquid ether after heating',None,'ether'),
 ('homonymA','store sealed archive inside cabinet','archive','scan sealed folder inside cabinet','ready','store sealed folder inside cabinet','archive','folder'),
 ('homonymB','open red directory during setup','directory','check red folder during setup','ready','open red folder during setup','directory','folder'),
]
# Additional live evidence creates two exact equally legitimate structural possibilities.
EXTRA=[('measure liquid oil after heating','oil')]
def training():
    out=[]
    for name,p,r,s,t,*_ in FAMILIES:
        out.append((name+'-schema',p,r))
        if name=='ambiguity':out.extend((name+'-competing',a,b) for a,b in EXTRA)
        out.append((name+'-support',s,t))
    return out
def cases():
    rows=[]
    for name,p,r,s,t,q,canonical,filler in FAMILIES:
        rows.append((name,'supported' if canonical else 'ambiguous',q,{canonical:filler} if canonical else {}))
        rows.append((name,'known',p,{}))
        rows.append((name,'unrelated','identify '+filler+' in a different context',{}))
        rows.append((name,'repeat',q+' '+filler,{}))
        parts=q.split();i=parts.index(filler);parts[i],parts[i+1]=parts[i+1],parts[i]
        rows.append((name,'reversed_local_order',' '.join(parts),{}))
        rows.append((name,'unknown',q.replace(filler,'unseenqzx'),{}))
    return rows
