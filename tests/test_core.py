from forge import calculate,chunks,verified,normalize,optimize
import pytest

def test_calculator():
    assert calculate('1200-100')==1100
    with pytest.raises(ValueError): calculate('__import__("os")')

def test_evidence():
    c=chunks([('a.txt','policy text')]); assert verified([{'id':c[0]['id'],'quote':'policy'}],c)
    assert not verified([{'id':c[0]['id'],'quote':'fake'}],c)

def test_normalize():
    d=normalize({'tools':['calculator','unknown'],'top_k':100}); assert d['tools']==['calculator'] and d['top_k']==8

def test_optimizer():
    d=normalize({'system_prompt':'Answer carefully','top_k':4}); new,changes=optimize(d,{'rows':[{'id':'1','passed':False,'failure':'retrieval_miss'}]}); assert new['top_k']==6 and d['top_k']==4 and changes[0]['failure_ids']==['1']
