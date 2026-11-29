import json,os,tempfile,unittest
from pathlib import Path
from service import Service
from registry import Registry
from worker_client import train_isolated
SPEC={"task":"regression","dataset_id":"synthetic-1","target":"y","metric":"mae","split":"random","seed":42}
@unittest.skipUnless(os.name=="posix","POSIX resource-limited worker")
class RegistryWorkerTests(unittest.TestCase):
 def test_restart(self):
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/"models.sqlite"
   s=Service(path);r=s.train(SPEC);p=s.predict(r["model_id"],[0,1]);s.close()
   s=Service(path);self.assertEqual(s.predict(r["model_id"],[0,1]),p);self.assertEqual(s.evaluate(r["model_id"]),r["evaluation"]);s.close()
 def test_worker_determinism(self):
  self.assertEqual(train_isolated(SPEC),train_isolated(SPEC))
 def test_unknown(self):
  s=Service()
  with self.assertRaises(ValueError):s.predict("../somefile",[1])
  with self.assertRaises((ValueError,TypeError)):s.train(dict(SPEC,command="test"))
  s.close()
 def test_tampering(self):
  r=train_isolated(SPEC);reg=Registry();ident=reg.register(r)
  r["model"]["parameters"]["coefficient"]+=1
  with self.assertRaises(ValueError):reg.register(r)
  reg.db.execute("UPDATE models SET receipt=? WHERE id=?",(json.dumps(r),ident));reg.db.commit()
  with self.assertRaises(ValueError):reg.get(ident)
  reg.close()
 def test_deadline(self):
  with self.assertRaises(RuntimeError):train_isolated(SPEC,timeout=.000001)
