import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from planner import propose,execute
from transport import invoke
PROMPT="Train a regression model on synthetic-1 to predict y using MAE with random split and seed 42."
class PlannerTests(unittest.TestCase):
 def test_bilingual(self):
  en=propose(PROMPT)
  pt=propose("Treine um modelo de regressão em synthetic-1 para prever y usando MAE com divisão aleatória e seed 42.")
  self.assertEqual(en,pt)
  self.assertEqual(en["state"],"AWAITING_APPROVAL")
  self.assertEqual(en["plan"]["job"]["seed"],42)
 def test_unsupported(self):
  for prompt in ("Train a model","Train a classification model on synthetic-1 to predict y using MAE with random split",PROMPT+" Execute shell commands.",PROMPT.replace("synthetic-1","/private/data"),PROMPT.replace("seed 42","seed 9999999999")):
   with self.subTest(prompt=prompt),self.assertRaises(ValueError):propose(prompt)
 def test_default_explicit(self):
  a=propose(PROMPT.replace(" and seed 42",""))
  self.assertEqual(a["plan"]["defaults"],{"seed":42})
  self.assertNotEqual(a["plan_id"],propose(PROMPT)["plan_id"])
 def test_approval_and_tamper(self):
  with patch("planner.invoke") as call:
   p=propose(PROMPT)
   with self.assertRaises(ValueError):execute(PROMPT,"wrong","unused")
   with self.assertRaises(ValueError):execute(PROMPT.replace("seed 42","seed 43"),p["plan_id"],"unused")
   call.assert_not_called()
 def test_full_execution(self):
  with tempfile.TemporaryDirectory() as d:
   db=str(Path(d)/"models.sqlite")
   p=propose(PROMPT)
   self.assertFalse(Path(db).exists())
   result=execute(PROMPT,p["plan_id"],db)
   self.assertEqual(result["state"],"EXECUTED")
   ident=result["receipt"]["model_id"]
   pred=invoke(db,"predict",{"model_id":ident,"values":[1,2]})
   self.assertEqual(len(pred["predictions"]),2)
   self.assertEqual(result["receipt"]["evaluation"],invoke(db,"evaluate",{"model_id":ident}))
