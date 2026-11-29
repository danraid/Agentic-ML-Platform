import json,os,sys,tempfile,threading,unittest,urllib.request,urllib.error
from pathlib import Path
from rest_server import create_server
from transport import invoke
from mcp import Client
from mcp.client.stdio import StdioServerParameters
SPEC={"task":"regression","dataset_id":"synthetic-1","target":"y","metric":"mae","split":"random","seed":42}
def decode_result(result):
 if result.is_error:raise ValueError("tool returned error")
 if result.structured_content is not None:
  obj=result.structured_content
 else:
  if len(result.content)!=1 or getattr(result.content[0],"type",None)!="text":raise ValueError("unexpected tool result")
  obj=json.loads(result.content[0].text)
 if isinstance(obj,dict) and set(obj)=={"result"} and isinstance(obj["result"],str):
  obj=json.loads(obj["result"])
 if not isinstance(obj,dict):raise ValueError("expected JSON object")
 return obj
class TransportTest(unittest.TestCase):
 def test_rest(self):
  with tempfile.TemporaryDirectory() as d:
   db=str(Path(d)/"models.sqlite")
   server=create_server(db,0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
   root=f"http://127.0.0.1:{server.server_address[1]}/v1/"
   def post(route,args):
    req=urllib.request.Request(root+route,data=json.dumps(args).encode(),headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=20) as r:return json.load(r)
   try:
    self.assertEqual(post("profile",{"dataset_id":"synthetic-1"})["rows"],120)
    trained=post("train",SPEC)
    ident=trained["model_id"]
    self.assertEqual(post("evaluate",{"model_id":ident}),trained["evaluation"])
    self.assertEqual(post("predict",{"model_id":ident,"values":[1,2]}),invoke(db,"predict",{"model_id":ident,"values":[1,2]}))
    with self.assertRaises(urllib.error.HTTPError) as e:post("train",dict(SPEC,command="arbitrary"))
    self.assertEqual(e.exception.code,400)
   finally:
    server.shutdown();thread.join();server.server_close()
 def test_bad_arguments(self):
  with tempfile.TemporaryDirectory() as d:
   db=str(Path(d)/"models.sqlite")
   with self.assertRaises(ValueError):invoke(db,"train",dict(SPEC,seed=True))
   with self.assertRaises(ValueError):invoke(db,"predict",{"model_id":"x","values":[1]})
   with self.assertRaises(ValueError):invoke(db,"shell",{})
class MCPTransportTest(unittest.IsolatedAsyncioTestCase):
 async def test_real_stdio_round_trip(self):
  with tempfile.TemporaryDirectory() as d:
   db=str(Path(d)/"models.sqlite")
   params=StdioServerParameters(command=sys.executable,args=[str(Path(__file__).resolve().parents[1]/"mcp_server.py")],env={"AGENTIC_ML_REGISTRY":db})
   async with Client(params) as client:
    tools=await client.list_tools()
    self.assertEqual({t.name for t in tools.tools},{"profile","train","evaluate","predict"})
    r=await client.call_tool("train",SPEC)
    self.assertFalse(r.is_error,r.content)
    trained=decode_result(r)
    self.assertEqual(set(trained),{"model_id","evaluation"})
    ident=trained["model_id"]
    self.assertEqual(trained["evaluation"],invoke(db,"evaluate",{"model_id":ident}))
    r=await client.call_tool("predict",{"model_id":ident,"values":[1.,2.]})
    self.assertFalse(r.is_error,r.content)
    self.assertEqual(decode_result(r),invoke(db,"predict",{"model_id":ident,"values":[1.,2.]}))
    r=await client.call_tool("evaluate",{"model_id":"bad"})
    self.assertTrue(r.is_error)
