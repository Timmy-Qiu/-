import unittest
from reward import citation,cite_reward,reward
class RewardTest(unittest.TestCase):
    def test_citation(self):
        target=['《中华人民共和国刑法》第二百三十四条','《民法典》第一千二百一十一条之一']
        self.assertEqual(cite_reward('',target),0)
        self.assertEqual(cite_reward('《刑法》第234条',target),1.1)
        self.assertEqual(cite_reward('《刑法》第23条',target),.5)
        self.assertEqual(cite_reward('《民法典》第1211条之1',target),1.1)
        self.assertNotEqual(citation('《民法典》第一百条'),citation('《民法典》第一百条第一款'))
        self.assertEqual(cite_reward('依据如下：'+target[0],target),0)
        self.assertEqual(cite_reward('、'.join(target),target),0)
    def test_joint(self):
        gold={'articles':[1,2],'charges':['甲']}
        self.assertAlmostEqual(reward('joint','{"articles":[2],"charges":["甲"]}',gold),5/6)
        self.assertEqual(reward('joint','[]',gold),0)
        self.assertEqual(reward('choice','A 或 B','A'),0)
