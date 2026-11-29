"""Small CPU-only reference runtime. No external code execution or arbitrary paths."""
import hashlib,json,math,random,statistics
from dataclasses import asdict
from ml_contract import Job

def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def digest(x):return hashlib.sha256(canonical(x)).hexdigest()

def synthetic(seed=2026,n=120):
 if not 20<=n<=10000:raise ValueError("invalid dataset size")
 r=random.Random(seed)
 return [{"x":x,"y":1.5+2.8*x+r.gauss(0,.25)} for x in [r.uniform(-4,4) for _ in range(n)]]

def split_indices(n,seed):
 if n<20:raise ValueError("at least 20 rows required")
 a=list(range(n));random.Random(seed).shuffle(a)
 k=int(.8*n);return a[:k],a[k:]

def ols(xs,ys):
 mx,my=statistics.mean(xs),statistics.mean(ys)
 v=sum((x-mx)**2 for x in xs)
 if v<=0:raise ValueError("constant feature")
 w=sum((x-mx)*(y-my) for x,y in zip(xs,ys))/v
 return {"intercept":my-w*mx,"coefficient":w}

def loss(y,p,metric):
 errors=[a-b for a,b in zip(y,p)]
 if len(y)!=len(p) or not y:raise ValueError("incompatible samples")
 return statistics.mean(abs(x) for x in errors) if metric=="mae" else math.sqrt(statistics.mean(x*x for x in errors))

def predict(model,xs):
 if model.get("schema_version")!="0.1":raise ValueError("unsupported schema")
 if not 1<=len(xs)<=10000:raise ValueError("invalid batch size")
 if any(type(x) not in (int,float) or not math.isfinite(x) for x in xs):raise ValueError("invalid numeric feature")
 return [model["parameters"]["intercept"]+model["parameters"]["coefficient"]*x for x in xs]

def train(job,rows):
 if job.task!="regression" or job.split!="random" or job.target!="y":raise ValueError("M1 supports random-split single-feature regression only")
 if job.dataset_id!="synthetic-1":raise ValueError("unregistered dataset")
 if not 20<=len(rows)<=10000:raise ValueError("invalid row count")
 if any(set(r)!={"x","y"} or any(type(v) not in (int,float) or not math.isfinite(v) for v in r.values()) for r in rows):raise ValueError("invalid rows")
 tr,te=split_indices(len(rows),job.seed)
 xs=[rows[i]["x"] for i in tr];ys=[rows[i]["y"] for i in tr]
 params=ols(xs,ys)
 model={"schema_version":"0.1","algorithm":"ordinary_least_squares","parameters":params,"feature":"x","target":"y",
 "dataset_sha256":digest(rows),"job":asdict(job),"split_sha256":digest({"train":tr,"test":te})}
 model_id=digest(model)
 ty=[rows[i]["y"] for i in te]
 pred=predict(model,[rows[i]["x"] for i in te])
 evidence={"metric":job.metric,"model_loss":loss(ty,pred,job.metric),"mean_baseline_loss":loss(ty,[statistics.mean(ys)]*len(te),job.metric),
 "train_n":len(tr),"test_n":len(te),"test_indices":te,"model_id":model_id}
 return {"model_id":model_id,"model":model,"evaluation":evidence}
