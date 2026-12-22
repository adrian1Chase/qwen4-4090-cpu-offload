"""Offline checks of the published sample set and the local HTTP client."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil
import unittest

import replay as r
import simulator
import protocol
from figure import draw


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.buffers = r.load(r.ROOT / "data")

    def test_integrity(self):
        r.verify_files()

    def test_medians_and_headline(self):
        stats = r.compare(self.rows, self.buffers, 1000.0, 2048.0)
        self.assertEqual([x["pass_both"] for x in stats], [0,5,5,0,0,0])
        a, b, c = stats[3:]
        self.assertLess(a["total_max_ms"], c["first_min_ms"])
        self.assertEqual(round(c["first_ms"]/a["first_ms"],2), 3.43)
        self.assertEqual(round(c["first_ms"]/1000,2), 2.63)
        self.assertEqual(round(c["after_first_ms"] - a["after_first_ms"]),285)
        self.assertEqual(a["model_mib"]-c["model_mib"],3584)
        self.assertEqual(c["median_free_floor_mib"]-a["median_free_floor_mib"],3428)
        self.assertEqual(round(100*(1-c["decode_tps"]/a["decode_tps"]),1),23.8)
        self.assertEqual([x["min_free_mib"] for x in (a,b,c)],[1602,2847,5030])
        for length in (512,4096):
            rows=[v for v in self.rows if v["length"]==length]
            self.assertEqual(len({v["prompt_sha"] for v in rows}),1)
            self.assertEqual(len({v["output_sha"] for v in rows}),3)
        self.assertTrue(all(x["output_variants"]==1 for x in stats))

    def test_limits_are_inclusive_and_per_request(self):
        self.assertEqual([x["pass_both"] for x in r.compare(self.rows,self.buffers,1000,1602)],[5,5,5,5,0,0])
        self.assertEqual(r.compare(self.rows,self.buffers,2000,3000)[4]["pass_both"],
                         sum(v["vram_free_mib_min"]>=3000 for v in self.rows if v["length"]==4096 and v["group"]=="B"))
        first = next(v for v in self.rows if v["length"]==512 and v["group"]=="A")
        deadline=first["ttft_ms"]
        at_limit=r.compare(self.rows,self.buffers,deadline,0)[0]["pass_both"]
        below=r.compare(self.rows,self.buffers,deadline-0.00001,0)[0]["pass_both"]
        self.assertEqual(at_limit,below+1)
        for bad in (-1, 0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                r.compare(self.rows,self.buffers,bad,0)

    def test_recreate_assets(self):
        with TemporaryDirectory() as d:
            d = Path(d)
            stats = r.compare(self.rows,self.buffers,1000.0,2048.0)
            r.write_csv(d/"summary.csv",stats)
            r.write_csv(d/"measurements.csv",self.rows)
            draw(stats,d/"first-text.svg","NVIDIA GeForce RTX 4090")
            for name in ["summary.csv","measurements.csv","figures/first-text.svg"]:
                self.assertEqual((d/Path(name).name).read_bytes(),(r.ROOT/name).read_bytes())

    def test_bad_data_fails_closed(self):
        for kind in ("trace","cached","truncated","warning","dropped","label","flags","buffers","phase"):
            with self.subTest(kind=kind), TemporaryDirectory() as tmp:
                d = Path(tmp)/"data"
                shutil.copytree(r.ROOT/"data",d)
                if kind in ("flags","buffers"):
                    f=d/"manifest.json"
                    m=json.loads(f.read_bytes())
                    g=m["groups"][-1]
                    if kind=="flags":
                        g["flags"][-1]="4"
                    else:
                        g["buffers_mib"]["CUDA0"] -= 1
                    f.write_text(json.dumps(m),encoding="utf-8")
                else:
                    f=d/("trace.jsonl" if kind=="trace" else "samples.jsonl")
                    records=r.report.read_rows(f)
                    if kind=="dropped":
                        records.pop()
                    elif kind=="trace":
                        records[-1]["events"][-1][0]+=25
                    else:
                        field,val={"cached":("cache_n",1),"truncated":("truncated",True),
                            "warning":("warnings",["failure"]),"label":("cpu_moe",4),
                            "phase":("phase","warm")}[kind]
                        records[-1][field]=val
                    f.write_text("".join(json.dumps(row)+"\n" for row in records),encoding="utf-8")
                with self.assertRaises(ValueError):
                    r.load(d)


class Client(unittest.TestCase):
    def test_stream_fixture(self):
        with simulator.fixture() as port:
            inputs=protocol.prompts(port)
            self.assertEqual(list(map(len,inputs.values())),[512,4096])
            row, trace={}, []
            protocol.trial(port, inputs[512], row, trace)
            self.assertEqual(row["predicted_n"],128)
            self.assertEqual(trace[0][1],0)
            self.assertAlmostEqual(row["ttft_ms"],trace[1][0],places=3)

    def test_reject_bad_stream(self):
        for cause in ("cache","short","empty","disconnect","truncated","bad_clock","error"):
            with self.subTest(cause=cause), simulator.fixture(cause) as port:
                with self.assertRaises(ValueError):
                    protocol.trial(port, [1]*512, {}, [])


if __name__=="__main__":
    unittest.main()
