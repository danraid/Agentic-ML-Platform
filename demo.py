import json
from service import Service
if __name__=="__main__":
 s=Service()
 spec={"task":"regression","dataset_id":"synthetic-1","target":"y","metric":"mae","split":"random","seed":42}
 result=s.train(spec)
 print(json.dumps({"profile":s.profile("synthetic-1"),"training":result,"predictions":s.predict(result["model_id"],[0,1,2]),"scope":"synthetic engineering demonstration only"},indent=2))
