"""In-memory tool-facing service; intentionally not a production or multi-tenant server."""
from ml_contract import Job
from ml_runtime import synthetic,train,predict
class Service:
 def __init__(self):self._models={}
 def profile(self,dataset_id):
  if dataset_id!="synthetic-1":raise ValueError("unknown dataset")
  rows=synthetic()
  return {"dataset_id":dataset_id,"rows":len(rows),"features":["x"],"target":"y","provenance":"original synthetic generator"}
 def train(self,spec):
  job=Job(**spec)
  result=train(job,synthetic())
  self._models[result["model_id"]]=result
  return {"model_id":result["model_id"],"evaluation":result["evaluation"]}
 def evaluate(self,model_id):
  if model_id not in self._models:raise ValueError("unknown model")
  return dict(self._models[model_id]["evaluation"])
 def predict(self,model_id,values):
  if model_id not in self._models:raise ValueError("unknown model")
  return predict(self._models[model_id]["model"],values)
