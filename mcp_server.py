"""Official MCP SDK adapter. Local stdio only; no arbitrary commands, paths or model code."""
import os,json
from mcp.server import MCPServer
from transport import invoke
def build_server(registry):
 server=MCPServer("Agentic ML Platform")
 @server.tool()
 def profile(dataset_id:str)->str:
  """Profile the registered synthetic dataset."""
  return json.dumps(invoke(registry,"profile",{"dataset_id":dataset_id}),allow_nan=False)
 @server.tool()
 def train(task:str,dataset_id:str,target:str,metric:str,split:str,seed:int=42)->str:
  """Train and register a bounded CPU regression model using a disjoint test set."""
  return json.dumps(invoke(registry,"train",dict(task=task,dataset_id=dataset_id,target=target,metric=metric,split=split,seed=seed)),allow_nan=False)
 @server.tool()
 def evaluate(model_id:str)->str:
  """Read the recorded held-out evaluation of a model."""
  return json.dumps(invoke(registry,"evaluate",{"model_id":model_id}),allow_nan=False)
 @server.tool()
 def predict(model_id:str,values:list[float])->str:
  """Predict numeric targets from a registered immutable model."""
  return json.dumps(invoke(registry,"predict",{"model_id":model_id,"values":values}),allow_nan=False)
 return server
if __name__=="__main__":
 build_server(os.environ.get("AGENTIC_ML_REGISTRY","models.sqlite")).run()
