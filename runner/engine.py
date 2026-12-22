"""Start one pinned process at a time. Always shut down the child we created."""
import os
import platform
import re
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
import meter
import simulator
from protocol import LOCK, ROOT, CTX, LENGTHS, REPEATS, request, prompts, trial, verify_file, append, save, dump, digest
from limits import Guard

class Capacity(RuntimeError):
    """Only confirmed device allocation failures are eligible for another split."""


def flags(mode,port,model,threads,n,lazy):
    base=["-m",str(model),"--host","127.0.0.1","--port",str(port),"-c",str(CTX),"-np","1",
          "-t",str(threads),"-tb",str(threads),"-ctk","f16","-ctv","f16","-b","512","-ub","256",
          "--no-warmup","--no-context-shift","--cache-ram","0","--no-cache-prompt"]
    if mode=="tiny":
        return base+["-ngl","0"]
    base+=["-lv","4","--no-mmproj","--spec-type","none","--lazy-mode",lazy]
    if n is None:
        # b13171 common/fit.cpp rejects user tensor overrides when computing a layout.
        return base+["--fit","on","-fitt","1024"]
    return base+["--fit","off","-ngl","all","-ot","per_layer_token_embd=CPU","--n-cpu-moe",str(n)]


def log_buffers(text):
    found=re.findall(r"(?:^|\s)(CUDA\d+|CPU(?:_Mapped|_Repack)?|CUDA_Host)\s+model buffer size\s*=\s*([\d.]+)\s+MiB",text,re.M)
    sizes={}
    for key,v in found:
        sizes[key]=round(sizes.get(key,0)+float(v),2)
    return sizes


def check_host(threads,expected=None):
    if not sys.platform.startswith("linux"):
        raise EnvironmentError("GPU experiment requires Linux /proc and CUDA")
    data=meter.devices()
    try:
        size=meter.vram_class(data["vram_mib"])
    except ValueError as e:
        raise EnvironmentError(str(e)) from e
    if expected is not None and size!=expected:
        raise EnvironmentError(f"requested {expected} GB but detected {size} GB")
    if not {16:14000,24:21000}[size]<=data["free_mib"]<=data["vram_mib"]:
        raise EnvironmentError("insufficient free memory on selected GPU")
    if data["host_limit_mib"]<44000 or data["available_mib"]<32000 or data["cpus"]<threads:
        raise EnvironmentError("insufficient host RAM or CPU quota")
    return dict(data,vram_class_gb=size)


def check_engine(binary,mode):
    p=subprocess.run([str(binary),"--version"],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                     text=True,errors="replace",timeout=15)
    revision=LOCK["llama_cpp"]["commit"][:7]
    if p.returncode or revision not in p.stdout:
        raise RuntimeError(f"need b13171 ({revision}), observed exit {p.returncode} and unverified build")
    return revision


def process_stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


@contextmanager
def server(binary,args,log,port,guard):
    guard()
    with log.open("xb") as f:
        # Drop ambient llama options and proxy credentials. Only localhost is used.
        env={k:v for k,v in os.environ.items() if not k.startswith("LLAMA_ARG_") and
             not any(tag in k.upper() for tag in ("TOKEN","PASSWORD","API_KEY","SECRET","PROXY"))}
        proc=subprocess.Popen([str(binary)]+args, stdout=f,stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL,cwd=binary.parent,env=env)
        timer=threading.Timer(max(0,guard.end-time.monotonic()),process_stop,args=(proc,))
        timer.daemon=True
        timer.start()
        try:
            t0=time.monotonic()
            while True:
                guard()
                if proc.poll() is not None:
                    text=log.read_text(encoding="utf-8",errors="replace")
                    if re.search(r"cudaMalloc.*failed|CUDA error: out of memory|failed to allocate.*CUDA\d+|cuda.*out of memory",text,re.I):
                        raise Capacity("CUDA allocation failed")
                    raise RuntimeError(f"llama-server exited ({proc.returncode}). Inspect {log.name}")
                if time.monotonic()-t0 > 300:
                    raise TimeoutError("model load timed out")
                try:
                    if request(port,"/health",timeout=2).get("status")=="ok":
                        break
                except (OSError,RuntimeError):
                    pass
                time.sleep(.15)
            yield proc, round(time.monotonic()-t0,3)
        finally:
            timer.cancel()
            process_stop(proc)
            timer.join(8)


def schedule():
    # Alternate short and long prompts; one warmup per cell.
    for i in range(REPEATS+1):
        for length in (LENGTHS if i%2==0 else LENGTHS[::-1]):
            yield ("warm" if i==0 else "measure"),length,i


def seek(probe,max_layers=40):
    """Find a feasible boundary assuming VRAM demand falls with CPU layers."""
    low=-1
    high=max_layers+1
    while high-low>1:
        mid=(high+low)//2
        if probe(mid):
            high=mid
        else:
            low=mid
    if high>max_layers:
        raise Capacity("no safe manual split")
    step=min(4,(max_layers-high)//2)
    if not step:
        raise Capacity("fewer than three distinct splits available")
    return [high,high+step,high+2*step]


class Run:
    def __init__(self,args):
        self.a=args
        self.out=Path(args.out).resolve()
        self.mode=args.mode
        self.gpu=self.mode=="gpu"
        self.guard=Guard(args.money["work_s"] if self.gpu else 1200)
        self.work_end=self.guard.end
        if self.gpu:
            self.guard.end=min(self.work_end,time.monotonic()+2700-args.money["elapsed_s"])
        self.meta=dict(mode=self.mode,run_status="started",ctx=CTX,repeats=REPEATS,
                       python=platform.python_version(),platform=platform.system(),
                       utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
                       groups=[],budget=args.money, threads=args.threads, prompts={},
                       weights={},source={p.name:digest(p.read_bytes()) for p in sorted(ROOT.glob("*.py"))},
                       lock_sha=digest((ROOT/"lock.json").read_bytes()))
        self.binary=Path(args.server).resolve() if args.server else None
        self.model=None
        self.levels=[]
        self.counter=0

    def checkpoint(self):
        save(self.out/"manifest.json",self.meta)

    def prepare(self):
        self.guard()
        if self.mode=="mock":
            return
        if not self.binary or not self.a.weights:
            raise ValueError("provide --server and --weights")
        if self.gpu:
            self.meta["hardware"]=check_host(self.a.threads,self.a.expect_vram)
            self.meta["expected_vram_gb"]=self.a.expect_vram
        self.meta["server_commit"]=check_engine(self.binary,self.mode)
        self.meta["server_exe_sha"]=digest(self.binary.read_bytes())
        spec=LOCK["q4" if self.gpu else "tiny"]
        for entry in spec["files"]:
            file=(Path(self.a.weights)/entry["name"]).resolve()
            self.meta["weights"][entry["name"]]=verify_file(file,entry,self.guard)
            if self.model is None:
                self.model=file

    def one(self,port,pid,group,phase,seq,tokens):
        self.guard()
        self.counter+=1
        key=f"{self.counter:03d}"
        row=dict(mode=self.mode,id=key,group=group["name"],cpu_moe=group["n"],lazy=group["lazy"],
                 phase=phase,repeat=seq,length=len(tokens),status="failed")
        trace=[]
        mon=meter.Monitor(pid) if self.gpu else None
        try:
            with (mon if mon else nullcontext()):
                trial(port,tokens,row,trace,self.guard,timeout=min(300,self.guard()))
            if mon:
                row.update(meter.reduce_samples(mon.data))
                row["warnings"]=meter.reasons(row)
            row["status"]="ok"
        except BaseException as e:
            row["reason"]=type(e).__name__+": "+str(e)[:220]
            raise
        finally:
            append(self.out/"trace.jsonl",dict(id=key,events=trace,telemetry=mon.data if mon else []))
            append(self.out/"samples.jsonl",row)
        return row

    def block(self,name,n,lazy="off",pilot=False):
        self.guard()
        if self.gpu:
            print(f"Starting {name}, CPU MoE layers={n}, lazy={lazy}",flush=True)
        group=dict(name=name,n=n,lazy=lazy,pilot=pilot,status="started")
        self.meta["groups"].append(group)
        log=self.out/(name+".log")
        self.checkpoint()
        if self.mode=="mock":
            context=simulator.fixture()
        else:
            with socket.socket() as s:
                s.bind(("127.0.0.1",0))
                port=s.getsockname()[1]
            argv=flags(self.mode,port,self.model,self.a.threads,n,lazy)
            group["flags"]=argv[2:]
            context=server(self.binary,argv,log,port,self.guard)
        try:
            with context as start:
                if self.mode=="mock":
                    port=start
                    pid=None
                else:
                    proc,group["startup_s"]=start
                    pid=proc.pid
                inputs=prompts(port)
                hashes={str(k):digest(dump(v).encode()) for k,v in inputs.items()}
                if self.meta["prompts"] and self.meta["prompts"]!=hashes:
                    raise RuntimeError("tokenization changed")
                self.meta["prompts"]=hashes
                plan=[("probe-warm",4096,0),("probe",4096,1)] if pilot else schedule()
                for phase,length,i in plan:
                    row=self.one(port,pid,group,phase,i,inputs[length])
                    if self.gpu and lazy=="off":
                        warnings=row["warnings"]
                        if "GPU margin below 1 GiB" in warnings:
                            raise Capacity("GPU margin below 1 GiB")
                        if "swapping" in warnings or "telemetry gap" in warnings:
                            raise RuntimeError("unsafe telemetry: "+str(warnings))
                        if "disk activity" in warnings and phase in ("probe","measure"):
                            raise RuntimeError("disk activity during resident comparison")
            group["status"]="ok"
        except Capacity as exc:
            group.update(status="capacity",reason=str(exc))
            if not pilot:
                raise
        except BaseException as exc:
            group.update(status="failed",reason=str(exc)[:200])
            raise
        finally:
            if log.exists():
                text=log.read_text(encoding="utf-8",errors="replace")
                group["buffers_mib"]=log_buffers(text)
                group["load_log_sha"]=digest(log.read_bytes())
            self.checkpoint()
            if self.gpu:
                print(name,group["status"],group.get("buffers_mib",{}),flush=True)
        return group["status"]=="ok"

    def run(self):
        self.out.mkdir(parents=True,exist_ok=False)
        self.checkpoint()
        try:
            self.prepare()
            if self.gpu:
                # The setup deadline includes template boot, compilation and model fetch.
                self.guard()
                self.block("auto-fit",None,pilot=True)
                self.guard()
                self.guard.end=self.work_end
                self.levels=seek(lambda n:self.block(f"probe-{n}",n,pilot=True))
            elif self.mode=="mock":
                self.levels=[16,20,24]
            else:
                self.levels=[0]
            self.meta["levels"]=self.levels
            for i,n in enumerate(self.levels):
                self.block("ABC"[i],n)
                if self.gpu:
                    gpu_buffers=[g["buffers_mib"].get("CUDA0",0) for g in self.meta["groups"] if not g["pilot"]]
                    if not gpu_buffers[-1] or (i and gpu_buffers[-1]>=gpu_buffers[-2]):
                        raise RuntimeError("missing or non-decreasing CUDA buffers, inspect logs")
            if self.mode!="tiny" and self.a.diagnostic:
                self.block("D",self.levels[0],"auto")
            self.guard()
            self.meta["run_status"]="finished"
        except BaseException as e:
            self.meta.update(run_status="interrupted",error=type(e).__name__+": "+str(e)[:220])
            raise
        finally:
            self.checkpoint()
