"""Linux /proc, cgroup-v2 and NVIDIA telemetry. No account IDs or process arguments saved."""
import os
import re
import subprocess
import threading
import time
from pathlib import Path

CG = Path("/sys/fs/cgroup")
MIB = 1 << 20


def vram_class(total):
    """Use physical VRAM reported by a single device. Never infer from a free-memory cap."""
    if type(total) is int:
        for nominal,low,high in ((16,14800,16640),(24,22000,24832)):
            if low<=total<=high:
                return nominal
    raise ValueError("need a physical 16 or 24 GB GPU")


def cmd(*args):
    return subprocess.check_output(args, text=True, timeout=8, stderr=subprocess.STDOUT).strip()


def optional(file, default=None):
    try:
        return Path(file).read_text().strip()
    except OSError:
        return default


def integer(path):
    v = optional(path, "")
    return int(v) if v.isdigit() else None


def smi(query):
    return cmd("nvidia-smi", "--query-gpu="+query, "--format=csv,noheader,nounits").splitlines()


def pairs(text):
    return {k:int(v) for k,v in re.findall(r"^([A-Za-z_0-9]+):\s+(\d+)",text,re.M)}


def cgroup_headroom(limit,used,stats):
    # A just-downloaded GGUF often accounts for most cgroup file cache.
    # Only discount clean, inactive file pages, never anonymous RAM.
    values={k:int(v) for k,v in re.findall(r"^(\w+) (\d+)$",stats,re.M)}
    cached=max(0,values.get("inactive_file",0)-values.get("file_dirty",0)-values.get("file_writeback",0))
    return (limit-used+min(cached,used))/MIB


def memory_limit():
    return integer(CG/'memory.max') or integer(CG/'memory/memory.limit_in_bytes')


def linux_sample(pid):
    proc = Path("/proc") / str(pid)
    status = pairs((proc/"status").read_text())
    stat = (proc/"stat").read_text().rsplit(")", 1)[1].split()
    iodata = pairs((proc/"io").read_text())
    host = pairs(Path("/proc/meminfo").read_text())
    mem_avail = host["MemAvailable"]/1024
    limit, used = memory_limit(), integer(CG/'memory.current')
    swap = integer(CG/'memory.swap.current')
    stats = optional(CG/'memory.stat','')
    if used is None and limit is not None:
        used = integer(CG/'memory/memory.usage_in_bytes')
        stats = optional(CG/'memory/memory.stat','').replace('total_','').replace('dirty ','file_dirty ').replace('writeback ','file_writeback ')
        fields = dict(line.split() for line in stats.splitlines())
        swap = int(fields['swap']) if 'swap' in fields else None
    if limit is not None and used is not None:
        mem_avail = min(mem_avail, cgroup_headroom(limit,used,stats))
    return {"rss_mib":status["VmRSS"]/1024, "swap_kib":status["VmSwap"],
            "cg_swap_bytes":swap,
            "avail_mib":round(mem_avail,2), "majflt":int(stat[9]), "minflt":int(stat[7]),
            "read_bytes":iodata["read_bytes"], "cpu_ticks":int(stat[11])+int(stat[12])}


def devices():
    result = smi("name,memory.total,memory.free,driver_version,pcie.link.gen.max,pcie.link.width.max")
    if len(result)!=1:
        raise RuntimeError("exactly one visible NVIDIA GPU required")
    name,total,free,driver,gen,width=map(str.strip,result[0].split(","))
    if "MIG" in name.upper():
        raise RuntimeError("MIG partitions are outside the single-card protocol")
    host = pairs(Path("/proc/meminfo").read_text())
    ram = min(host["MemTotal"]/1024, (memory_limit() or 1<<60)/MIB)
    cpu = re.search(r"^model name\s*:\s*(.*)", Path("/proc/cpuinfo").read_text(),re.M)
    quota=optional(CG/"cpu.max","max 100000").split()
    if not (CG/'cpu.max').exists():
        q = integer(CG/'cpu/cpu.cfs_quota_us')
        period = integer(CG/'cpu/cpu.cfs_period_us')
        if q and period:
            quota = [str(q), str(period)]
    cores=len(os.sched_getaffinity(0))
    if quota[0]!="max":
        cores=min(cores, int(quota[0])/int(quota[1]))
    return dict(gpu=name,vram_mib=int(total),free_mib=int(free),driver=driver,
                pcie_max_gen=gen,pcie_max_width=width,cpu=cpu[1] if cpu else "unknown",
                host_limit_mib=int(ram), cpu_quota=quota, cpus=cores,
                numa=optional(CG/"cpuset.mems.effective"),ticks_per_sec=os.sysconf("SC_CLK_TCK"),
                has_cgroup_v2=(CG/"memory.current").exists(), available_mib=linux_sample(os.getpid())["avail_mib"])


def reduce_samples(data):
    if len(data)<2:
        raise ValueError("insufficient memory samples")
    result = {"observations":len(data)}
    for key in ("rss_mib","swap_kib","vram_used_mib","cg_swap_bytes"):
        vals = [s[key] for s in data if s.get(key) is not None]
        result[key+"_peak"] = max(vals) if vals else None
    for key in ("avail_mib","vram_free_mib"):
        result[key+"_min"] = min(s[key] for s in data)
    for key in ("majflt","minflt","read_bytes","cpu_ticks","cg_swap_bytes"):
        a,b = data[0].get(key), data[-1].get(key)
        result[key+"_delta"] = b-a if a is not None and b is not None else None
    result["max_interval_ms"]=round(max(b["ms"]-a["ms"] for a,b in zip(data,data[1:])),2)
    return result


def reasons(s):
    problems=[]
    if s["vram_free_mib_min"] < 1024:
        problems.append("GPU margin below 1 GiB")
    if s["swap_kib_peak"] or (s["cg_swap_bytes_delta"] or 0)>0:
        problems.append("swapping")
    if s["majflt_delta"] or s["read_bytes_delta"]:
        problems.append("disk activity")
    if s["max_interval_ms"]>2000:
        problems.append("telemetry gap")
    return problems


class Monitor:
    def __init__(self,pid):
        self.pid=pid
        self.stop=threading.Event()
        self.error=None
        self.data=[]
        self.thread=threading.Thread(target=self.run,daemon=True)
    def sample(self):
        row=linux_sample(self.pid)
        line=smi("memory.used,memory.free,utilization.gpu")[0].split(",")
        row.update(vram_used_mib=int(line[0]),vram_free_mib=int(line[1]),
                   gpu_pct=int(line[2]) if line[2].strip().isdigit() else None,
                   ms=round(1000*(time.monotonic()-self.t),3))
        self.data.append(row)
    def run(self):
        try:
            while not self.stop.wait(.25):
                self.sample()
        except Exception as exc:
            self.error=exc
    def __enter__(self):
        self.t=time.monotonic()
        self.sample()
        self.thread.start()
        return self
    def __exit__(self,typ,exc,tb):
        self.stop.set()
        self.thread.join(10)
        if exc is None:
            if self.error or self.thread.is_alive():
                raise RuntimeError("GPU telemetry interrupted") from self.error
            self.sample()
