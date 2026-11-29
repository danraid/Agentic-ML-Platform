"""Bounded development comparison. Expected labels are never sent to the proposal model."""
import json,os,pathlib,sys,time
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from llm_planner import propose,config
from planner import propose as baseline
from ml_runtime import digest
def score_case(case,method,call):
 start=time.monotonic()
 try:
  result=call(case["prompt"])
  predicted=result["plan"]["job"] if result["state"]=="AWAITING_APPROVAL" else None
  if result["state"] not in {"AWAITING_APPROVAL","REJECTED"}:raise ValueError("unexpected state")
  return {"id":case["id"],"method":method,"status":"OBSERVED","decision":result["state"],"predicted":predicted,"correct":predicted==case["expected"],"provenance":result.get("provenance"),"elapsed_seconds":time.monotonic()-start}
 except ValueError as e:
  if method=="deterministic":return {"id":case["id"],"method":method,"status":"OBSERVED","decision":"REJECTED","predicted":None,"correct":case["expected"] is None,"elapsed_seconds":time.monotonic()-start}
  return {"id":case["id"],"method":method,"status":"ERROR","correct":False,"error":type(e).__name__,"elapsed_seconds":time.monotonic()-start}
 except Exception as e:return {"id":case["id"],"method":method,"status":"ERROR","correct":False,"error":type(e).__name__,"elapsed_seconds":time.monotonic()-start}
def main():
 dataset=json.loads((ROOT/"benchmarks/prompt_development.json").read_text())
 cases=dataset["cases"];cfg=config()
 if len(cases)!=6 or len({c["id"] for c in cases})!=6:raise ValueError("unexpected development case inventory")
 rows=[score_case(c,"deterministic",baseline) for c in cases]
 live=cfg["enabled"] and cfg["configured"]
 if live:rows += [score_case(c,"llm",propose) for c in cases]
 else:rows += [{"id":c["id"],"method":"llm","status":"NOT_RUN","correct":False,"reason":"disabled or missing credential"} for c in cases]
 summary={m:{"assigned":len(cases),"observed":sum(r["status"]=="OBSERVED" for r in rows if r["method"]==m),"correct":sum(r["correct"] for r in rows if r["method"]==m),"errors":sum(r["status"]=="ERROR" for r in rows if r["method"]==m)} for m in ("deterministic","llm")}
 out={"stage":"DEVELOPMENT_ONLY","confirmation":False,"config":cfg,"dataset_sha256":digest(dataset),"summary":summary,"rows":rows}
 d=ROOT/"evidence";d.mkdir(exist_ok=True)
 (d/"prompt-development.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
 print(json.dumps({"summary":summary,"live_enabled":live}))
 return int(live and summary["llm"]["errors"]>0)
if __name__=="__main__":raise SystemExit(main())
