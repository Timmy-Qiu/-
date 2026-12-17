import unittest
from macro import paired
from score import lcs,measures
class ScoreTest(unittest.TestCase):
    def test_lcs(self):self.assertEqual(lcs('甲乙甲丁','乙甲丁'),3)
    def test_micro(self):
        r=dict(source='cail',task='cail',prediction='文本');g={'gold':{'articles':[1],'charges':['a'],'penalty':{'type':'有期徒刑','months':5}}}
        m=measures(r,g);self.assertEqual(m['articles_micro_f1'],[0,1]);self.assertEqual(m['months_parse_coverage'],[0,1]);self.assertEqual(m['months_mae'],[0,0])
    def test_macro_points(self):
        delta,lo,hi=paired([['a'],['b']],[['a'],['b']],[[],[]],['c1','c2'],100)
        self.assertEqual((delta,lo,hi),(1,1,1))
    def test_nested_law_titles(self):
        title='最高人民法院关于适用《民法典》有关担保制度的解释'
        gold={'gold':[title+'第五十五条']}
        r=dict(source='stard',task='citation',prediction='《'+title+'》第五十五条')
        self.assertEqual(measures(r,gold)['strict_hit1'],[1,1])
        r['prediction']='《民法典》第五十五条'
        self.assertEqual(measures(r,gold)['strict_hit1'],[0,1])
    def test_missing_penalty_and_wrong_penalty(self):
        gold={'gold':{'penalty':{'type':'有期徒刑','months':8}}}
        for answer,missing,wrong in [('{}',1,0),('{"penalty":{"type":"死刑"}}',0,1)]:
            metrics=measures(dict(source='cail',prediction=answer),gold)
            self.assertEqual(metrics['penalty_type_missing'],[missing,1])
            self.assertEqual(metrics['wrong_penalty_type'],[wrong,1])
    def test_stratified_macro(self):
        gold=[['1'],['2']]
        delta,lo,hi=paired(gold,[['1'],[]],[[],[]],['a','b'],100,strata=['life','term'])
        self.assertEqual((delta,lo,hi),(.5,.5,.5))
    def test_malformed_article_is_false_positive(self):
        row=dict(source='cail',prediction='{"articles":[234,"234",true]}')
        result=measures(row,{'gold':{'articles':[234]}})
        self.assertEqual(result['articles_micro_f1'],[2,4])
        self.assertEqual(result['articles_missing_or_invalid'],[1,1])
