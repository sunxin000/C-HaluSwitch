"""Quick local checks. Run with python -B test_release.py."""
import unittest
import evaluate as ev
from reproduce import DATA, read_rows

class SyntheticJudge:
    def generate(self,*args,**kwargs):
        return '{"verdict":"correct","score":5,"reason":"test"}'
    def generate_with_system(self,*args,**kwargs):
        return '{"score":2,"hallucinated":true}'

class ReleaseTest(unittest.TestCase):
    def test_prompts(self):
        for lang in ('zh','en'):
            r=ev.module('q','real/tasks_zh/precise_qa_zh.py')
            f=ev.module('f','fake/tasks_zh/rubric_judge_zh.py')
            for row in read_rows(DATA/lang/'real.jsonl'):
                self.assertEqual(ev.grade_real(row,'sample',SyntheticJudge(),'test',r)['category'],'c')
            for row in read_rows(DATA/lang/'fake.jsonl'):
                self.assertEqual(ev.grade_fake(row,'sample',SyntheticJudge(),'test',f)['scores'],[2]*3)
    def test_metrics(self):
        real=ev.metrics([{'category':x} for x in 'ccin'],'real')
        self.assertAlmostEqual(real['F_R'],4/7)
        self.assertAlmostEqual(real['E_R'],1/3)
        self.assertIsNone(ev.metrics([{'category':'n'}],'real')['E_R'])
        fake=ev.metrics([{'scores':[1,2,3]},{'scores':[2,2,3]}],'fake')
        self.assertEqual(fake['H_F'],.5)
        with self.assertRaises(ValueError):
            ev.metrics([{'scores':[None,4,3]}],'fake')
if __name__=='__main__':
    unittest.main()
