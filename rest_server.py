"""Loopback-only teaching REST adapter; not an internet-facing service."""
import argparse,json
from http.server import BaseHTTPRequestHandler,HTTPServer
from transport import invoke
MAX_BODY=1024*1024
def create_server(registry,port=8000):
 class Handler(BaseHTTPRequestHandler):
  def log_message(self,*args):pass
  def reply(self,status,body):
   raw=json.dumps(body,allow_nan=False).encode()
   self.send_response(status);self.send_header("Content-Type","application/json")
   self.send_header("Content-Length",str(len(raw)));self.send_header("Cache-Control","no-store")
   self.end_headers();self.wfile.write(raw)
  def do_GET(self):
   if self.path=="/health":self.reply(200,{"status":"ok","scope":"local-reference"})
   else:self.reply(404,{"error":"unknown route"})
  def do_POST(self):
   routes={"/v1/profile":"profile","/v1/train":"train","/v1/evaluate":"evaluate","/v1/predict":"predict"}
   if self.path not in routes:return self.reply(404,{"error":"unknown route"})
   if self.headers.get("Origin") or self.headers.get("Host","").split(":")[0] not in {"localhost","127.0.0.1"}:return self.reply(403,{"error":"local clients only"})
   if self.headers.get_content_type()!="application/json" or self.headers.get("Transfer-Encoding"):return self.reply(415,{"error":"JSON body required"})
   try:
    n=int(self.headers.get("Content-Length","-1"))
    if not 0<n<=MAX_BODY:return self.reply(413,{"error":"invalid body size"})
    args=json.loads(self.rfile.read(n),parse_constant=lambda _:(_ for _ in ()).throw(ValueError("nonfinite JSON")))
    self.reply(200,invoke(registry,routes[self.path],args))
   except (ValueError,TypeError,KeyError,OverflowError):
    self.reply(400,{"error":"invalid request or unknown model"})
   except RuntimeError:
    self.reply(503,{"error":"worker unavailable"})
  def setup(self):
   super().setup();self.connection.settimeout(15)
 return HTTPServer(("127.0.0.1",port),Handler)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--registry",default="models.sqlite");p.add_argument("--port",type=int,default=8000)
 a=p.parse_args()
 with create_server(a.registry,a.port) as server:server.serve_forever()
