"""Rebuild tables solely from the on-disk records. Never mix simulation with hardware."""
from collections import Counter
import csv
import json
import statistics
from html import escape
from pathlib import Path
from protocol import REPEATS, LOCK, LENGTHS, validate, digest, ROOT, save
from meter import reasons, reduce_samples, vram_class

LABELS={"mock":"SYNTHETIC • pipeline test only", "tiny":"CPU SMOKE • stories260K only",
        "gpu":"Qwen4 Q4 • device run • manual log review required"}
METRICS=["ttft_ms","prefill_tps","decode_tps","elapsed_ms","vram_used_mib_peak",
         "vram_free_mib_min","rss_mib_peak","avail_mib_min","majflt_delta","read_bytes_delta",
         "swap_kib_peak","max_interval_ms"]


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(l) for l in file if l.strip()]


def table(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,keys,lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k:"'"+v if isinstance(v,str) and v.startswith(("=","+","-","@")) else v
                        for k,v in r.items()})


def check(ok,text):
    if not ok:
        raise ValueError(text)


def stats(values):
    return round(statistics.median(values),4),round(min(values),4),round(max(values),4)


def audit(folder,meta,rows,traces):
    mode=meta["mode"]
    check(mode in LABELS and meta["run_status"]=="finished","run not complete")
    check(meta["ctx"]==8192 and meta["repeats"]==REPEATS,"protocol drift")
    groups=meta["groups"]
    check(all(g["status"]=="ok" or g["pilot"] and g["status"]=="capacity" for g in groups),"bad group")
    check(meta["lock_sha"]==digest((ROOT/"lock.json").read_bytes()),"lock mismatch")
    levels=meta["levels"]
    check((mode=="tiny" and levels==[0]) or
          (mode!="tiny" and len(levels)==3 and 0<=levels[0]<levels[1]<levels[2]<=40),"bad levels")
    block={g["name"]:g for g in groups}
    check(len(block)==len(groups),"duplicate block")
    for i,n in enumerate(levels):
        g=block["ABC"[i]]
        check(g["n"]==n and g["lazy"]=="off" and not g["pilot"],"inconsistent placement labels")
    if "D" in block:
        check(block["D"]["lazy"]=="auto" and block["D"]["n"]==levels[0],"bad disk diagnostic")
    check([g["name"] for g in groups if not g["pilot"]]==list("ABC"[:len(levels)])+(["D"] if "D" in block else []),
          "extra or missing group")
    check(len(rows)==len(traces) and len(rows)>0 and len({r["id"] for r in rows})==len(rows),"trace count or ID")
    if mode!="mock":
        check(all(g["name"] in {"auto-fit","A","B","C","D"} or
                  g["name"] in {"probe-"+str(i) for i in range(41)} for g in groups),
              "unexpected log name")
        sel="tiny" if mode=="tiny" else "q4"
        check(meta["weights"]=={f["name"]:f["sha256"] for f in LOCK[sel]["files"]},"bad model")
        for g in groups:
            check(digest((folder/(g["name"]+".log")).read_bytes())==g["load_log_sha"],"log edited")
    if mode=="gpu":
        check(meta["server_commit"]==LOCK["llama_cpp"]["commit"][:7],"unpinned build")
        hw=meta["hardware"]
        size=vram_class(hw["vram_mib"])
        check(hw["vram_class_gb"]==size and meta.get("expected_vram_gb") in (None,size),
              "GPU size mismatch")
        check("MIG" not in hw["gpu"].upper(),"not a full GPU")
        check("auto-fit" in block and block["auto-fit"]["pilot"] and
              "-ot" not in block["auto-fit"]["flags"],"bad calibration block")
        check(any(g["pilot"] and g["n"]==levels[0] and g["status"]=="ok" for g in groups),
              "no successful lower bound probe")
        vals=[block[k]["buffers_mib"].get("CUDA0",0) for k in "ABC"]
        check(vals[0]>vals[1]>vals[2]>0,"unconfirmed placement: inspect model buffer lines")
        for k in "ABC":
            opts=block[k]["flags"]
            for flag,value in [("--n-cpu-moe",str(block[k]["n"])),("--lazy-mode","off"),("--fit","off"),
                               ("-ngl","all"),("-ot","per_layer_token_embd=CPU"),("-c","8192"),("-np","1"),
                               ("-ctk","f16"),("-ctv","f16"),("--spec-type","none"),("-t",str(meta["threads"]))]:
                check(opts[opts.index(flag)+1]==value,"wrong controlled flag")
            check("--no-cache-prompt" in opts,"prefix reuse enabled")
    expected=Counter((name,length,"warm" if i==0 else "measure",i) for name,g in block.items()
                     if not g["pilot"] for length in LENGTHS for i in range(REPEATS+1))
    actual=Counter()
    for r,trace in zip(rows,traces):
        check(trace["id"]==r["id"] and r["mode"]==mode,"mixed/mismatched data")
        group=block[r["group"]]
        check(r["lazy"]==group["lazy"] and r["cpu_moe"]==group["n"],"wrong placement")
        if group["pilot"]:
            check(r["phase"] in ("probe","probe-warm"),"pilot contamination")
            continue
        check(r["status"]=="ok","failed sample")
        validate(r)
        a=trace["events"]
        check(len(a)==r["chunks"] and a[-1][2] and sum(bool(t[2])for t in a)==1,"bad terminal trace")
        check(all(0<=x[0]<=y[0] for x,y in zip(a,a[1:])),"non-monotonic event times")
        first=next((t[0] for t in a if t[1]),-1)
        check(abs(first-r["ttft_ms"])<.001 and abs(a[-1][0]-r["elapsed_ms"])<.001,"timing trace mismatch")
        check(r["prompt_sha"]==meta["prompts"][str(r["length"])],"prompt drift")
        if mode=="gpu":
            metrics=reduce_samples(trace["telemetry"])
            check(all(abs(s["vram_free_mib"]+s["vram_used_mib"]-hw["vram_mib"])<1024
                      for s in trace["telemetry"]),"inconsistent GPU telemetry")
            check(all(metrics[k]==r[k] for k in metrics),"telemetry mismatch")
            if r["phase"]=="measure" and r["group"]!="D":
                check(not reasons(metrics),"non-resident or unstable primary run")
        actual[(r["group"],r["length"],r["phase"],r["repeat"])]+=1
    check(expected==actual,"missing or duplicated trial")
    return [r for r in rows if r["phase"]=="measure"]


def summarize(kept):
    result=[]
    ref={}
    for key in sorted({(r["group"],r["length"]) for r in kept}):
        name,n=key
        selected=[r for r in kept if (r["group"],r["length"])==key]
        item=dict(group=name,length=n,role="disk diagnostic" if name=="D" else "main",
                  cpu_moe=selected[0]["cpu_moe"],lazy=selected[0]["lazy"],count=len(selected))
        for metric in METRICS:
            if metric not in selected[0]:
                continue
            for k,v in zip(("median","min","max"),stats([r[metric] for r in selected])):
                item[metric+"_"+k]=v
        if name=="A":
            ref[n]=item
        for k in ("ttft_ms","decode_tps","prefill_tps"):
            if name!="D":
                item[k+"_pct_vs_A"]=round(100*(item[k+"_median"]/ref[n][k+"_median"]-1),2)
        result.append(item)
    return result


def chart(title,summary):
    h=142+44*len(summary)
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{h}" viewBox="0 0 1000 {h}">',
         '<rect width="100%" height="100%" fill="#112336"/>',
         '<g font-family="Arial, sans-serif" fill="#edf6ff">',
         f'<text x="32" y="40" font-size="21">{escape(title)}</text>',
         '<g font-size="15"><text x="32" y="80">Group / prompt</text>']
    for x,key,label,color in [(236,"ttft_ms","First content • ms","#4dd8cb"),(630,"decode_tps","Decode • tok/s","#ffbd72")]:
        svg.append(f'<text x="{x}" y="80">{label}</text>')
        scale=242/max(r[key+"_max"] for r in summary)
        for i,r in enumerate(summary):
            y=113+i*44
            if x==236:
                hint=" (auto)" if r["group"]=="D" else ""
                svg.append(f'<text x="32" y="{y+5}">{r["group"]}{hint}  /  {r["length"]}</text>')
            v=r[key+"_median"]
            svg.append(f'<rect x="{x}" y="{y-9}" width="{scale*v:.2f}" height="18" rx="3" fill="{color}"/>')
            svg.append(f'<path d="M{x+scale*r[key+"_min"]:.2f} {y} H{x+scale*r[key+"_max"]:.2f}" stroke="white" stroke-width="2"/>')
            svg.append(f'<text x="{x+258}" y="{y+5}">{v:,.2f}</text>')
    svg.append(f'<text x="32" y="{h-18}" fill="#b5cede">Medians with observed range • five trials per cell • D excluded from CPU comparisons</text></g></g></svg>')
    return "\n".join(svg)


def analyze(path):
    folder=Path(path)
    # Check the archived inputs before regenerating derivatives.
    checksums=folder/"SHA256SUMS"
    if checksums.exists():
        hashes={line.split("  ",1)[1]:line[:64] for line in checksums.read_text(encoding="utf-8").splitlines()}
        for name in ("manifest.json","trace.jsonl","samples.jsonl"):
            check(hashes.get(name)==digest((folder/name).read_bytes()),"input checksum mismatch: "+name)
    meta=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    rows=read_rows(folder/"samples.jsonl")
    kept=audit(folder,meta,rows,read_rows(folder/"trace.jsonl"))
    result=summarize(kept)
    title=LABELS[meta["mode"]]
    if meta["mode"]=="gpu":
        hw=meta["hardware"]
        title=f"Qwen4 35B Q4 • {hw['gpu']} ({hw['vram_class_gb']}GB) • CPU offload"
        for row in result:
            row.update(gpu=hw["gpu"],vram_class_gb=hw["vram_class_gb"],vram_mib=hw["vram_mib"])
    for row in result:
        row["mode"]=meta["mode"]
    table(folder/"samples.csv",rows)
    table(folder/"summary.csv",result)
    lines=["# "+title,"",f"{len(kept)} measured requests. Warmups and placement probes excluded.",
           "No inference about a fully GPU-resident model. Timings below are medians, with min–max in CSV.",
           "", "| Group | CPU layers | Input | n | TTFT ms | Prefill tok/s | Decode tok/s | Decode Δ vs A |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in result:
        diff=f"{r['decode_tps_pct_vs_A']:+.1f}%" if "decode_tps_pct_vs_A" in r else "separate"
        lines.append(f"| {r['group']} | {r['cpu_moe']} | {r['length']} | {r['count']} | "
                     f"{r['ttft_ms_median']:.2f} | {r['prefill_tps_median']:.2f} | {r['decode_tps_median']:.2f} | {diff} |")
    lines+=["","![TTFT and decode](comparison.svg)","", "Confirm placement in the startup logs before using a hardware result."]
    if any(r["group"]=="D" for r in result):
        lines.append("D is a lazy-mode diagnostic only.")
    if meta["mode"]=="gpu":
        lines.extend(["",f"Device reports {hw['vram_mib']} MiB. A/B/C change the number of CPU expert layers only.",
                      "This run does not compare different physical VRAM capacities."])
    (folder/"report.md").write_bytes(("\n".join(lines)+"\n").encode())
    (folder/"comparison.svg").write_bytes(chart(title,result).encode())
    save(folder/"summary.json",dict(mode=meta["mode"],title=title,measured=len(kept),groups=result))
    return len(kept)
