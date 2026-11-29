"""Execute the fixed CPU worker with deadline and a minimal environment."""
import json,os,pathlib,subprocess,sys
from dataclasses import asdict
from ml_contract import Job
from registry import Registry
def train_isolated(spec,timeout=10):
 job=Job(**spec)
 payload=json.dumps(asdict(job),allow_nan=False).encode()
 if len(payload)>16384:raise ValueError("oversized request")
 worker=pathlib.Path(__file__).resolve().with_name("worker.py")
 if os.name!="posix":raise RuntimeError("POSIX worker resource controls required")
 try:
  r=subprocess.run([sys.executable,"-I",str(worker)],input=payload,capture_output=True,timeout=timeout,check=False,
    env={"LANG":"C.UTF-8","PATH":os.defpath},cwd=worker.parent,start_new_session=True)
 except subprocess.TimeoutExpired as e:raise RuntimeError("worker deadline exceeded") from e
 if r.returncode or len(r.stdout)>1048576:raise RuntimeError("worker rejected job or exceeded resource budget")
 result=json.loads(r.stdout)
 Registry.verify(result)
 return result
