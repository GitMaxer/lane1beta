import unittest
from temporal_connectome import Link, Transport, adapt_delay

class Tests(unittest.TestCase):
    def test_causality(self):
        q=Transport(); q.emit(Link(1,3,2),.5)
        self.assertEqual(q.advance(2),[])
        self.assertEqual(q.advance(3),[(3,1,1.)])
    def test_order(self):
        q=Transport(); q.emit(Link(2,5,1),1); q.emit(Link(1,2,1),1)
        self.assertEqual(q.advance(10),[(2,1,1),(5,2,1)])
    def test_ties(self):
        q=Transport(); q.emit(Link(2,1,1),1); q.emit(Link(1,1,1),1)
        self.assertEqual(q.advance(1),[(1,2,1),(1,1,1)])
    def test_snapshot(self):
        q=Transport(); link=Link(1,3,2); q.emit(link,1)
        link=Link(1,1,9); q.emit(link,1)
        self.assertEqual(q.advance(3),[(1,1,9),(3,1,2)])
    def test_skip(self):
        q=Transport(); q.emit(Link(0,100,1),1)
        self.assertEqual(q.next_tick(),100); q.advance(100)
        self.assertIsNone(q.next_tick())
    def test_clock(self):
        q=Transport(); q.advance(2)
        with self.assertRaises(ValueError): q.advance(1)
    def test_delay(self):
        self.assertEqual([adapt_delay(3,8),adapt_delay(3,1),adapt_delay(32,40)],[4,2,32])
    def test_invalid(self):
        q=Transport()
        with self.assertRaises(ValueError): q.emit(Link(0,0,1),1)
        self.assertIsNone(q.next_tick())
if __name__=="__main__": unittest.main()
