"""Local typed ML service. No network endpoint or multi-tenant guarantee."""
from ml_contract import Job
from ml_runtime import synthetic,predict
from registry import Registry
from worker_client import train_isolated
class Service:
 def __init__(self,registry_path=":memory:"):
  self.registry=Registry(registry_path)
 def profile(self,dataset_id):
  if dataset_id!="synthetic-1":raise ValueError("unknown dataset")
  rows=synthetic()
  return {"dataset_id":dataset_id,"rows":len(rows),"features":["x"],"target":"y","provenance":"original synthetic generator"}
 def train(self,spec):
  job=Job(**spec)
  if job.task!="regression" or job.split!="random" or job.target!="y" or job.dataset_id!="synthetic-1":raise ValueError("unsupported job")
  result=train_isolated(spec)
  ident=self.registry.register(result)
  return {"model_id":ident,"evaluation":result["evaluation"]}
 def evaluate(self,model_id):
  return dict(self.registry.get(model_id)["evaluation"])
 def predict(self,model_id,values):
  return predict(self.registry.get(model_id)["model"],values)
 def close(self):self.registry.close()
