"""Generate an accessible SVG from the six medians. The two milestones are separate medians."""
from html import escape
from math import ceil


def draw(rows, path, device):
    width, height = 1240, 1010
    ink, secondary = "#102c39", "#49606a"
    teal, orange, grid = "#006e66", "#b1491f", "#d4e1df"
    name = device.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "")
    upper = max(4, ceil(max(r["total_ms"] for r in rows) / 1000))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
           f'width="{width}" height="{height}" role="img" aria-labelledby="t d">',
           '<title id="t">Qwen4 35B time to first content and completion</title>',
           '<desc id="d">' + escape(" ".join(
               f"{r['input_tokens']} input tokens, {r['cpu_expert_layers']} CPU expert layers, "
               f"first {r['first_ms']:.1f} ms, complete {r['total_ms']:.1f} ms." for r in rows)) + '</desc>',
           '<g font-family="Segoe UI, Arial, sans-serif">']

    def rect(x, y, w, h, fill, radius=0):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}"/>')

    def text(x, y, label, size, color=ink, weight=400, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}" fill="{color}">{escape(label)}</text>')

    def point(x, y, color, square=False):
        if square:
            rect(x-10, y-10, 20, 20, color, 3)
        else:
            out.append(f'<circle cx="{x}" cy="{y}" r="11" fill="{color}"/>')

    left, right = 236, 1128
    def xcoord(ms):
        return round(left + (right-left)*ms/(upper*1000))
    rect(0, 0, width, height, "#f6f9f8")
    rect(0, 0, 12, height, teal)
    text(56, 59, "SILICON & AI PULSE     /     QWEN4 35B", 23, teal, 700)
    text(1180, 59, f"{name}   ·   UD-Q4_K_M", 23, secondary, 600, "end")
    text(54, 132, "How long did the reply take?", 56, ink, 700)
    point(69, 191, teal)
    text(96, 200, "First text", 28, teal, 700)
    point(310, 191, orange, True)
    text(337, 200, "128 tokens complete", 28, orange, 700)
    text(1180, 200, "Seconds from request start", 26, secondary, 400, "end")
    for block, length in enumerate((4096, 512)):
        y = 272 + 336*block
        rect(48, y-32, 1130, 1, grid)
        text(56, y+13, f"{length:,} input tokens", 30, ink, 700)
        for i in range(5):
            x = xcoord(i*upper*250)
            rect(x, y+47, 2, 246, grid)
            if i:
                text(x, y+13, f"{i*upper/4:g} s", 23, secondary, 500, "middle")
        for j, r in enumerate(sorted((r for r in rows if r["input_tokens"]==length),
                                     key=lambda r: r["cpu_expert_layers"])):
            line = y+98+87*j
            a, b = xcoord(r["first_ms"]), xcoord(r["total_ms"])
            text(56, line+8, str(r["cpu_expert_layers"])+" layers", 27, ink, 600)
            rect(left, line-3, right-left, 6, "#dde6e5", 2)
            rect(left, line-4, a-left, 8, "#81c6bb", 3)
            rect(a, line-4, b-a, 8, "#e9ab87", 3)
            point(a, line, teal)
            point(b, line, orange, True)
            # Avoid overlapping a close pair on an unusually slow host.
            for x, value, color, side in [(a,r["first_ms"],teal,-1),(b,r["total_ms"],orange,1)]:
                anchor = "middle" if b-a >= 90 else ("end" if side == -1 else "start")
                text(x, line-21, f"{value/1000:.2f}", 29, color, 700, anchor)
    rect(48, 921, 1130, 1, grid)
    text(56, 957, "Layer counts refer to experts on the CPU. The embedding table stays on the CPU.", 24, secondary)
    text(56, 989, "Each mark is a median of five requests. The prompt cache was disabled.", 24, secondary)
    out.append("</g></svg>")
    path.write_bytes(("\n".join(out)+"\n").encode("utf-8"))
