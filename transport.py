"""Shared, strict application contract for local REST and MCP adapters."""
import math,re
from contextlib import contextmanager
from service import Service

TOOLS={"profile","train","evaluate","predict"}
def job_spec(spec):
 if not isinstance(spec,dict):raise ValueError("object required")
 required={"task","dataset_id","target","metric","split"}
 if not required<=spec.keys() or spec.keys()-required-{"seed"}:raise ValueError("invalid job fields")
 if any(type(spec[k]) is not str for k in required):raise ValueError("job fields must be strings")
 seed=spec.get("seed",42)
 if type(seed) is not int or not 0<=seed<=2**32-1:raise ValueError("invalid seed")
 if spec["task"]!="regression" or spec["dataset_id"]!="synthetic-1" or spec["target"]!="y" or spec["split"]!="random" or spec["metric"] not in {"mae","rmse"}:raise ValueError("unsupported job")
 return dict(spec,seed=seed)
def model_id(value):
 if not isinstance(value,str) or not re.fullmatch(r"[a-f0-9]{64}",value):raise ValueError("invalid model id")
 return value
def values(xs):
 if not isinstance(xs,list) or not 1<=len(xs)<=10000:raise ValueError("invalid batch")
 if any(type(x) not in (int,float) or not math.isfinite(x) or abs(x)>1e12 for x in xs):raise ValueError("invalid numeric feature")
 return xs
@contextmanager
def local_service(registry):
 service=Service(registry)
 try:yield service
 finally:service.close()
def invoke(registry,tool,args):
 if tool not in TOOLS or not isinstance(args,dict):raise ValueError("unknown tool or invalid arguments")
 with local_service(registry) as service:
  if tool=="profile":
   if set(args)!={"dataset_id"} or args["dataset_id"]!="synthetic-1":raise ValueError("unknown dataset")
   return service.profile(args["dataset_id"])
  if tool=="train":
   return service.train(job_spec(args))
  if tool=="evaluate":
   if set(args)!={"model_id"}:raise ValueError("invalid arguments")
   return service.evaluate(model_id(args["model_id"]))
  if set(args)!={"model_id","values"}:raise ValueError("invalid arguments")
  return {"predictions":service.predict(model_id(args["model_id"]),values(args["values"]))}
