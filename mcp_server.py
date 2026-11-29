"""Official MCP SDK adapter. Local stdio only; no arbitrary commands, paths or model code."""
import os
from mcp.server import MCPServer
from transport import invoke
def build_server(registry):
 server=MCPServer("Agentic ML Platform")
 @server.tool()
 def profile(dataset_id:str)->dict:
  """Profile the registered synthetic dataset."""
  return invoke(registry,"profile",{"dataset_id":dataset_id})
 @server.tool()
 def train(task:str,dataset_id:str,target:str,metric:str,split:str,seed:int=42)->dict:
  """Train and register a bounded CPU regression model using a disjoint test set."""
  return invoke(registry,"train",dict(task=task,dataset_id=dataset_id,target=target,metric=metric,split=split,seed=seed))
 @server.tool()
 def evaluate(model_id:str)->dict:
  """Read the recorded held-out evaluation of a model."""
  return invoke(registry,"evaluate",{"model_id":model_id})
 @server.tool()
 def predict(model_id:str,values:list[float])->dict:
  """Predict numeric targets from a registered immutable model."""
  return invoke(registry,"predict",{"model_id":model_id,"values":values})
 return server
if __name__=="__main__":
 build_server(os.environ.get("AGENTIC_ML_REGISTRY","models.sqlite")).run()
