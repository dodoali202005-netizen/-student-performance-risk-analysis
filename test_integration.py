import unittest
import pandas as pd
import numpy as np
from integration import predict,ROOT
class IntegrationTests(unittest.TestCase):
 def setUp(self): self.x=pd.read_csv(ROOT/'phase2/X_test.csv',index_col=0)
 def test_saved_results(self):
  for s in ('main','early'):
   got=predict(self.x,s); expected=pd.read_csv(ROOT/f'integrated_{s}_predictions.csv',index_col=0); pd.testing.assert_frame_equal(got,expected,check_dtype=False)
 def test_early_no_grades(self): pd.testing.assert_frame_equal(predict(self.x,'early'),predict(self.x.drop(columns=['G1','G2']),'early'))
 def test_invalid(self):
  for x in (self.x.drop(columns='studytime'),self.x.assign(studytime=99),self.x.assign(absences=-1),self.x.assign(school='unknown'),self.x.assign(age=np.nan)):
   with self.assertRaises(ValueError): predict(x)
 def test_single(self): self.assertEqual(len(predict(self.x.iloc[:1])),1)
if __name__=='__main__': unittest.main()
