from tools.prepare_educational_documents import stratified_family_splits,read_sources,LICENSE
import gzip,json,hashlib


def test_stratified_book_split_is_deterministic_and_complete():
    families={**{f'a{i}':'a' for i in range(13)},'b0':'b','c0':'c','c1':'c'}
    result=stratified_family_splits(families)
    assert result==stratified_family_splits(dict(reversed(list(families.items()))))
    assert set(result)==set(families)
    assert {result[k] for k in families if families[k]=='a'}=={'train','dev','reserve'}
    assert result['b0']=='train' and {result['c0'],result['c1']}=={'train','dev'}


def test_pinned_source_and_cross_split_paragraph_exclusion(tmp_path):
    fam={f'book{i}':'phys' for i in range(3)};assignment=stratified_family_splits(fam)
    rows=[]
    shared=('This chapter explains an example with a measured scientific concept and an independent observation. '*5)
    for k in fam:
        text=shared+'\n'+('A different descriptive educational passage about a scientific family '+k+' develops its context and analysis. '*45)
        rows.append({'source':'libretexts','text':text,'metadata':{'license':LICENSE,'book_url':k,'author':'Fixture',
                 'title':k,'url':'https://phys.libretexts.org/'+k}})
    p=tmp_path/'data.json.gz'
    with gzip.open(p,'wt') as f:
        for r in rows:f.write(json.dumps(r)+'\n')
    receipt={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
    audit=[{'book_url':k,'status':'page_cc_by_4_confirmed','http_status':200} for k in fam]
    docs,counts=read_sources(p,receipt,audit)
    assert len(docs)==1 and docs[0][0]=='reserve' and counts['cross_split_exact_long_paragraph_excluded']==2
    import pytest
    with pytest.raises(ValueError,match='archive mismatch'):read_sources(p,{**receipt,'sha256':'0'*64},audit)
