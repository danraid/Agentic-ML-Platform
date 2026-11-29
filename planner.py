"""Deterministic controlled-language parser, not a general LLM or security boundary."""
import argparse,hashlib,hmac,json,re
from transport import job_spec,invoke
from ml_runtime import canonical
EN=re.compile(r"train (?:a )?(?:linear )?regression(?: model)? on (synthetic-1) (?:to predict|predicting) (y) using (mae|rmse) with (?:a )?random split(?: and seed ([0-9]{1,10}))?\.?",re.I)
PT=re.compile(r"treine (?:um )?(?:modelo de )?regressão(?: linear)? (?:em|com) (synthetic-1) para prever (y) usando (mae|rmse) com divisão aleatória(?: e seed ([0-9]{1,10}))?\.?",re.I)
def propose(prompt):
 if not isinstance(prompt,str) or not 1<=len(prompt)<=500 or any(ord(c)<32 for c in prompt):raise ValueError("invalid prompt")
 match=EN.fullmatch(prompt.strip()) or PT.fullmatch(prompt.strip())
 if match is None:raise ValueError("unsupported or ambiguous request; specify dataset, target, metric and split")
 dataset,target,metric,seed=match.groups()
 spec=job_spec({"task":"regression","dataset_id":dataset.lower(),"target":target.lower(),"metric":metric.lower(),"split":"random","seed":int(seed) if seed else 42})
 plan={"schema_version":"0.1","operation":"train","job":spec,"defaults":{"seed":42} if seed is None else {},"data_policy":"original synthetic data","scope":"local CPU regression"}
 return {"plan":plan,"plan_id":hashlib.sha256(canonical(plan)).hexdigest(),"state":"AWAITING_APPROVAL"}
def execute(prompt,approved_plan_id,registry):
 proposed=propose(prompt)
 if not isinstance(approved_plan_id,str) or not hmac.compare_digest(approved_plan_id,proposed["plan_id"]):raise ValueError("approval does not match the plan")
 receipt=invoke(registry,"train",proposed["plan"]["job"])
 return {"plan_id":proposed["plan_id"],"state":"EXECUTED","receipt":receipt}
def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument("prompt")
 parser.add_argument("--registry",default="models.sqlite")
 parser.add_argument("--approve",help="exact plan ID from a separate planning invocation")
 args=parser.parse_args()
 try:result=execute(args.prompt,args.approve,args.registry) if args.approve is not None else propose(args.prompt)
 except (ValueError,TypeError,RuntimeError) as e:
  parser.exit(2,"Plan refused: "+str(e)+"\n")
 print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
if __name__=="__main__":main()
