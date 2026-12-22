"""Loopback fixture for protocol tests. Synthetic numbers have no hardware meaning."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from contextlib import contextmanager
from threading import Thread
from protocol import dump, OUTPUT


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, data, mime="application/json"):
        enc=data.encode()
        self.send_response(200)
        self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(enc)))
        self.end_headers()
        self.wfile.write(enc)

    def do_GET(self):
        self.reply('{"status":"ok"}')

    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path=="/tokenize":
            self.reply(dump({"tokens":list(body["content"].encode())}))
            return
        if (self.path!="/completion" or body["cache_prompt"] is not False or body["n_predict"]!=OUTPUT
                or not body["stream"] or not body["ignore_eos"]):
            self.send_error(400)
            return
        n=len(body["prompt"])
        fault=self.server.fault
        final={"content":"","stop":True,"stop_type":"limit","truncated":False,
               "tokens_evaluated":n,"tokens_predicted":OUTPUT,
               "timings":{"prompt_n":n,"cache_n":0,"predicted_n":OUTPUT,"prompt_ms":n*2,
                          "prompt_per_second":500,"predicted_ms":(OUTPUT-1)*10,"predicted_per_second":100}}
        if fault=="cache":
            final["timings"]["cache_n"]=12
        if fault=="short":
            final["timings"]["predicted_n"]=7
            final["stop_type"]="eos"
        if fault=="truncated":
            final["truncated"]=True
        if fault=="bad_clock":
            final["timings"]["prompt_ms"]=0
        s=': ping\r\n\r\ndata: {"stop":false,"content":""}\r\n\r\n'
        if fault!="empty":
            s+='data: {"stop":false,"content":"合成"}\n\ndata: {"stop":false,"content":"demo"}\n\n'
        if fault=="error":
            s+='data: {"error":{"message":"test"}}\n\n'
        if fault!="disconnect":
            s+="data: "+dump(final)+"\n\n"
        self.reply(s+"data: [DONE]\n\n","text/event-stream")


@contextmanager
def fixture(fault=None):
    with ThreadingHTTPServer(("127.0.0.1",0), Handler) as server:
        server.fault=fault
        t=Thread(target=server.serve_forever,args=(0.025,),daemon=True)
        t.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            t.join()
