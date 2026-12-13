import unittest
import pandas as pd
from bonus import answer,simulate,ROOT
from integration import predict
class BonusTests(unittest.TestCase):
 def test_questions(self):
  for q,expected in [('How many students are in the dataset?','649'),('Which cluster has higher risk?','26.07%'),('Classification model accuracy','88.46%')]:
   self.assertIn(expected,answer(q)[0])
 def test_unknown(self): self.assertEqual(answer('weather tomorrow')[1],'')
 def test_scenarios(self):
  x=pd.read_csv(ROOT/'phase2/X_train.csv',index_col=0).iloc[0].to_dict()
  for scenario in ['main','early']:
   for change in [{'studytime':4},{'absences':0},{'schoolsup':'yes' if x['schoolsup']=='no' else 'no'}]:
    a=simulate(x,change,scenario); b=predict([x,{**x,**change}],scenario); pd.testing.assert_frame_equal(a.reset_index(drop=True),b.reset_index(drop=True))
if __name__=='__main__': unittest.main()
