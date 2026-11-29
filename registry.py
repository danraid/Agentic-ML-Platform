"""Content-addressed registry with local SQLite persistence and receipt integrity."""
import json,re,sqlite3
from ml_runtime import canonical,digest
class Registry:
 def __init__(self,path=":memory:"):
  self.db=sqlite3.connect(path)
  self.db.execute("CREATE TABLE IF NOT EXISTS models (id TEXT PRIMARY KEY, receipt TEXT NOT NULL, sha TEXT NOT NULL)")
  self.db.commit()
 @staticmethod
 def verify(receipt):
  if set(receipt)!={"model_id","model","evaluation"}:raise ValueError("invalid receipt")
  ident=receipt["model_id"]
  if not isinstance(ident,str) or not re.fullmatch(r"[a-f0-9]{64}",ident):raise ValueError("invalid model id")
  if digest(receipt["model"])!=ident or receipt["evaluation"].get("model_id")!=ident:raise ValueError("receipt integrity failure")
  return ident
 def register(self,receipt):
  ident=self.verify(receipt)
  text=canonical(receipt).decode()
  checksum=digest(receipt)
  with self.db:
   self.db.execute("INSERT OR IGNORE INTO models VALUES (?,?,?)",(ident,text,checksum))
   row=self.db.execute("SELECT sha FROM models WHERE id=?",(ident,)).fetchone()
   if row[0]!=checksum:raise ValueError("conflicting receipt")
  return ident
 def get(self,ident):
  if not isinstance(ident,str) or not re.fullmatch(r"[a-f0-9]{64}",ident):raise ValueError("unknown model")
  row=self.db.execute("SELECT receipt,sha FROM models WHERE id=?",(ident,)).fetchone()
  if not row:raise ValueError("unknown model")
  result=json.loads(row[0])
  if digest(result)!=row[1] or self.verify(result)!=ident:raise ValueError("stored receipt integrity failure")
  return result
 def close(self):self.db.close()
