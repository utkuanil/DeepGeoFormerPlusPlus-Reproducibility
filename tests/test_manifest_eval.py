import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from prepare_data import manifest, audit, EXPECTED
from evaluate import metrics, paired

class ManifestTests(unittest.TestCase):
    def test_stable_split(self):
        rows=[{'relative_path':f'{c}/{j:04}.png','class':c,'sha256':f'{c}_{j}'}
              for c in EXPECTED for j in range(20)]
        a=manifest(rows,42,False);b=manifest(rows,42,False)
        self.assertEqual(a,b)
        self.assertEqual(98,len([x for x in a if x['split']=='train']))
        self.assertEqual(21,len([x for x in a if x['split']=='test']))
    def test_duplicate_detection(self):
        rows=[{'sha256':'same','class':'biotite','split':'train'},
              {'sha256':'same','class':'biotite','split':'test'}]
        a=audit(rows)
        self.assertEqual(a['cross_split_sha256_groups_NEW_split_only'],1)

class EvaluationTests(unittest.TestCase):
    def test_paired_difference(self):
        base=[{'relative_path':str(i),'true_class':'biotite','predicted_class':'biotite'} for i in range(10)]
        other=[dict(r) for r in base]
        for i in (1,2,3):other[i]['predicted_class']='pyrite'
        out=paired(base,other)
        self.assertEqual(out['b'],3);self.assertEqual(out['c'],0)
        self.assertEqual(out['paired_error_risk_difference_pp'],30)
    def test_perfect_metrics(self):
        rows=[{'relative_path':c,'true_class':c,'predicted_class':c} for c in ('biotite','bornite','chrysocolla','malachite','muscovite','pyrite','quartz')]
        m=metrics(rows)
        self.assertAlmostEqual(m['accuracy'],1.0)
        self.assertAlmostEqual(m['macro_f1'],1.0)

if __name__=='__main__': unittest.main()
