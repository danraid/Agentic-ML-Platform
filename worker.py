"""Fixed entry point; accepts a validated job, never code, filenames or commands."""
import json,os,pathlib,sys
# Python isolated mode removes the script directory; restore only the trusted implementation path.
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
import resource
from ml_contract import Job
from ml_runtime import synthetic,train
def main():
 resource.setrlimit(resource.RLIMIT_CPU,(4,4))
 resource.setrlimit(resource.RLIMIT_AS,(256*1024*1024,256*1024*1024))
 resource.setrlimit(resource.RLIMIT_FSIZE,(1024*1024,1024*1024))
 resource.setrlimit(resource.RLIMIT_CORE,(0,0))
 raw=sys.stdin.buffer.read(16385)
 if len(raw)>16384:raise ValueError("oversized request")
 spec=json.loads(raw)
 result=train(Job(**spec),synthetic())
 print(json.dumps(result,allow_nan=False))
if __name__=="__main__":
 try:main()
 except (ValueError,TypeError,KeyError,MemoryError):
  sys.exit(2)
