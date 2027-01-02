import unittest
try:from .profile_inventory_gy22 import graph_records,closure,scc,PKG
except ImportError:from profile_inventory_gy22 import graph_records,closure,scc,PKG
class TestProfileInventory(unittest.TestCase):
    def test_import_context_and_exact_closure(self):
        data={'__init__':b'', 'a':b'from .b import X\nfrom . import c\ndef f():\n from .d import Y\n try:\n  from external import z\n except ImportError:\n  import b\n',
              'b':b'from .a import X\n','c':b'from goa_yellow import d\n','d':b'def g():\n from .e import Z\n','e':b''}
        r=graph_records(data);p=dict(roots=('a',),exclusions=(('d','e','g'),))
        allset,parent=closure(p,r);self.assertEqual(allset,set(('__init__','a','b','c','d')))
        eager,_=closure(p,r,eager=True);self.assertEqual(eager,allset) # c eagerly imports d
        self.assertIn(['a','b'],scc(allset,r,p,eager=False))
        self.assertTrue(any(x['kind']=='external' and x['lazy'] and x['conditions']==('try',) for x in r['a']['edges']))
        self.assertTrue(any(x['style']=='standalone_absolute' for x in r['a']['edges']))
    def test_dynamic_and_lazy_cycle(self):
        data={'__init__':b'','a':b'def f():\n importlib.import_module(".b", __package__)\n __import__(name)\n',
              'b':b'def g():\n from .a import f\n'}
        r=graph_records(data);p=dict(roots=('a',))
        allset,_=closure(p,r);eager,_=closure(p,r,eager=True)
        self.assertEqual(allset,set(('__init__','a','b')));self.assertEqual(eager,set(('__init__','a')))
        self.assertEqual(scc(allset,r,p,eager=False),[['a','b']]);self.assertEqual(scc(eager,r,p,eager=True),[])
        self.assertTrue(any(x['literal'] is None for x in r['a']['dynamic']))
    def test_explicit_restricted_fast_lazy_exclusions(self):
        data={'__init__':b'','fast_menu':b'from .types import T\ndef dispatch():\n from .cognitive_menu import dispatch\ndef _dispatch_current_explicit():\n from .path_read import read_path\n',
              'types':b'','cognitive_menu':b'from .graph import X\n','graph':b'','path_read':b'from .routing_mode import Mode\n','routing_mode':b''}
        r=graph_records(data)
        base=dict(roots=('fast_menu',),exclusions=(('fast_menu','cognitive_menu','dispatch'),('fast_menu','path_read','_dispatch_current_explicit')))
        strict=dict(roots=('fast_menu',),exclusions=(('fast_menu','cognitive_menu','dispatch'),))
        self.assertEqual(closure(base,r)[0],{'__init__','fast_menu','types'})
        self.assertEqual(closure(strict,r)[0],{'__init__','fast_menu','types','path_read','routing_mode'})
        self.assertEqual(closure(strict,r,eager=True)[0],{'__init__','fast_menu','types'})
if __name__=='__main__':unittest.main()
