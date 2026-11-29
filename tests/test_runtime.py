import unittest,math
from ml_contract import Job
from ml_runtime import synthetic,train,split_indices,predict
from service import Service
class RuntimeTest(unittest.TestCase):
 def setUp(self):
  self.job=Job("regression","synthetic-1","y","mae","random")
 def test_determinism(self):
  a=train(self.job,synthetic());b=train(self.job,synthetic())
  self.assertEqual(a,b)
  self.assertLess(a["evaluation"]["model_loss"],a["evaluation"]["mean_baseline_loss"])
 def test_split(self):
  tr,te=split_indices(120,42)
  self.assertFalse(set(tr)&set(te))
  self.assertEqual(sorted(tr+te),list(range(120)))
 def test_no_test_label_leakage(self):
  data=synthetic();a=train(self.job,data)
  for i in a["evaluation"]["test_indices"]:data[i]["y"]+=100
  b=train(self.job,data)
  self.assertEqual(a["model"]["parameters"],b["model"]["parameters"])
  self.assertGreater(b["evaluation"]["model_loss"],a["evaluation"]["model_loss"])
 def test_service(self):
  s=Service();r=s.train(vars(self.job))
  self.assertEqual(s.profile("synthetic-1")["rows"],120)
  self.assertEqual(s.evaluate(r["model_id"]),r["evaluation"])
  self.assertEqual(len(s.predict(r["model_id"],[0,1])),2)
  with self.assertRaises(ValueError):s.predict("invalid",[0])
  with self.assertRaises(ValueError):s.predict(r["model_id"],[math.nan])
 def test_unsupported(self):
  with self.assertRaises(ValueError):train(Job("classification","synthetic-1","y","f1","random"),synthetic())
  with self.assertRaises(ValueError):train(Job("regression","other","y","mae","random"),synthetic())
