import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from llm_planner import propose,execute,config,request_model,validate_reply
PROMPT="Please fit a linear regression on synthetic-1 to estimate y; measure MAE, use a random train-test split and seed 17."
JOB={"task":"regression","dataset_id":"synthetic-1","target":"y","metric":"mae","split":"random","seed":17}
def fixture(job=JOB,decision="propose"):
 return lambda prompt:(json.dumps({"decision":decision,"job":job}),{"provider":"test_fixture","requested_model":"none"})
class LLMPlannerTest(unittest.TestCase):
 def test_config(self):
  self.assertFalse(config({})["configured"])
  self.assertFalse(config({"OPENAI_API_KEY":"fixture"})["enabled"])
  self.assertTrue(config({"OPENROUTER_API_KEY":"fixture","ENABLE_LLM_LIVE":"true"})["configured"])
  with self.assertRaises(RuntimeError):request_model(PROMPT,{})
 def test_plan_and_execution(self):
  with tempfile.TemporaryDirectory() as d:
   db=str(Path(d)/"models.sqlite")
   p=propose(PROMPT,fixture())
   self.assertEqual(p["state"],"AWAITING_APPROVAL")
   self.assertEqual(p["plan"]["job"],JOB)
   self.assertFalse(Path(db).exists())
   r=execute(PROMPT,p,p["plan_id"],db)
   self.assertEqual(r["receipt"]["evaluation"]["test_n"],24)
 def test_approval_and_tampering(self):
  p=propose(PROMPT,fixture())
  with patch("llm_planner.invoke") as call:
   with self.assertRaises(ValueError):execute(PROMPT,p,"bad","unused")
   with self.assertRaises(ValueError):execute(PROMPT+" changed",p,p["plan_id"],"unused")
   p["plan"]["job"]["seed"]=19
   with self.assertRaises(ValueError):execute(PROMPT,p,p["plan_id"],"unused")
   call.assert_not_called()
 def test_bad_output(self):
  for job in (dict(JOB,command="shell"),dict(JOB,dataset_id="/tmp/data"),dict(JOB,seed=True),dict(JOB,metric="accuracy")):
   with self.subTest(job=job),self.assertRaises(ValueError):propose(PROMPT,fixture(job))
  for text in ("not JSON",'{"decision":"reject","decision":"propose","job":null}','{"decision":"propose","job":null}','{"decision":"reject","job":null,"extra":1}'):
   with self.assertRaises(ValueError):validate_reply(text)
 def test_default_and_reject(self):
  job=dict(JOB);del job["seed"]
  p=propose(PROMPT,fixture(job))
  self.assertEqual(p["plan"]["defaults"],{"seed":42})
  self.assertEqual(propose("unsupported",fixture(None,"reject"))["state"],"REJECTED")
