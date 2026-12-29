"""Disjoint lexical families; same fixed algorithm and criteria as PLAN.md."""
FAMILIES=[
 ('german','prüfe neue Datei vor Sicherung','Datei','öffne neue Liste vor Sicherung','fertig','prüfe neue Liste vor Sicherung','Datei','Liste'),
 ('arabic','سجل لون ورد قبل فحص','ورد','راقب لون ليل قبل فحص','تم','سجل لون ليل قبل فحص','ورد','ليل'),
 ('greek','γράψε νέο κύμα πριν δοκιμή','κύμα','μέτρα νέο νέφος πριν δοκιμή','έτοιμο','γράψε νέο νέφος πριν δοκιμή','κύμα','νέφος'),
 ('prefix2','review fresh reception after inspection','reception','record fresh receptor after inspection','ready','review fresh receptor after inspection','reception','receptor'),
 ('two_centers','sort blue glass beside shelf','glass','check blue stone beside shelf','ready','sort blue stone beside shelf',None,'stone'),
 ('transferA','archive cold mercury within vessel','mercury','check cold silver within vessel','ready','archive cold silver within vessel','mercury','silver'),
 ('transferB','rank refined platinum against alloy','platinum','list refined silver against alloy','ready','rank refined silver against alloy','platinum','silver'),
]
EXTRA=[('sort blue coral beside shelf','coral')]
def training():
    out=[]
    for name,p,r,s,t,*_ in FAMILIES:
        out.append((name+'-schema',p,r))
        if name=='two_centers':out.extend((name+'-competing',a,b) for a,b in EXTRA)
        out.append((name+'-support',s,t))
    return out
def cases():
    rows=[]
    for name,p,r,s,t,q,canonical,filler in FAMILIES:
        rows.append((name,'supported' if canonical else 'ambiguous',q,{canonical:filler} if canonical else {}))
        rows.append((name,'known',p,{}))
        rows.append((name,'unrelated','identify '+filler+' in a different context',{}))
        rows.append((name,'negated','not '+q,{}))
        parts=q.split();i=parts.index(filler);parts[i],parts[i+1]=parts[i+1],parts[i]
        rows.append((name,'reversed_local_order',' '.join(parts),{}))
        rows.append((name,'unknown',q.replace(filler,'unseenqzx'),{}))
    return rows
