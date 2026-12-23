"""Check the sampling lock and paired comparisons independently of image inference."""
import gzip
import hashlib
import itertools
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.paired21 import paired_analysis as a


class Paired21Test(unittest.TestCase):
    def test_protocol(self):
        server=Path(a.__file__).parent/"server"
        allocation=json.loads((a.ROOT/"allocation.json").read_bytes())
        reader=json.loads((a.ROOT/"reader.json").read_bytes())
        extra=json.loads((a.ROOT/"impact_protocol.json").read_bytes())
        def sha(file):
            return hashlib.sha256(file.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
        self.assertEqual(sha(server/"pair_issue.py"),allocation["code"])
        self.assertEqual(sha(server/"pair_read.py"),reader["reader"])
        self.assertEqual(sha(server/"impact_bank.py"),extra["script"])
        self.assertEqual(sha(a.ROOT/"allocation.json"),reader["release"])
        self.assertEqual(reader["release"],extra["release"])
        self.assertEqual(allocation["groups"]*a.BLOCK,a.N)
        self.assertEqual(allocation["seed"],a.SEED)
        self.assertEqual(tuple(allocation["schedule"]),a.TASKS[:8])
        self.assertEqual(sha(a.ROOT/"scalar_thresholds.json"),allocation["thresholds"])
        caps=json.loads((a.ROOT/"scalar_thresholds.json").read_bytes())
        self.assertEqual({k:caps[k]["cutoff"] for k in a.METHODS},a.CUTOFF)
        pos=extra["positions"]
        self.assertEqual((len(pos),len({i//20 for i in pos}),sum(i%2 for i in pos)),(24,24,12))

    def test_published_panel(self):
        panel = json.loads((a.ROOT / "paired.json").read_bytes())["all"]["common"]
        lines = (a.ROOT.parents[1] / "README.md").read_text(encoding="utf-8").splitlines()
        for key, label, arrow in (
            ("normal_total", "正常图通过", " ↑"),
            ("rewrite_total", "改写误放", " ↓"),
            ("keep", "同一来源六项正常图全部通过", " ↑"),
            ("joint", "联合成功", " ↑"),
            ("strict", "联合成功且八次编号正确、两次改写都有有效分数", " ↑"),
        ):
            row = panel[key]
            line = (f"| {label} /{row['denominator']:,}{arrow} | "
                    f"{row['lite']:,} | {row['tripwire']:,} |")
            self.assertEqual(lines.count(line), 1, key)

    def test_randomization(self):
        for observed in ([0], [1,0,1,-2,2], [3,-1,0,1,5,-2], [-1]*10):
            seen=abs(sum(observed))
            ref=sum(abs(sum(x*y for x,y in zip(observed,sign)))>=seen
                    for sign in itertools.product((-1,1),repeat=len(observed)))
            self.assertEqual(a.sign_test(observed),ref/2**len(observed))
        self.assertEqual(a.sign_test([1]*50),2/(2**50))
        with self.assertRaises(ValueError):
            a.sign_test([])

    def test_holm(self):
        self.assertEqual(a.holm({"A":.01,"B":.012,"C":.2}),{"A":.03,"B":.03,"C":.2})
        with self.assertRaises(ValueError):
            a.holm({"bogus":float("nan")})

    def test_resampling(self):
        left=np.arange(40)<20
        right=~left
        d=a.paired(left,right)
        self.assertEqual(d["blocks"],2)
        self.assertEqual(d["difference"],0)
        self.assertEqual(d["ci95"],[-1,1])
        self.assertEqual(d["p"],1)
        for x,y in (([0]*19,[1]*19),([0]*20,[1]*21),([2]*20,[0]*20)):
            with self.assertRaises(ValueError):
                a.paired(x,y)

    def test_decomposition(self):
        for x,y,z,w in itertools.product((0,1),repeat=4):
            impact=a.decompose([x],[y],[z],[w])
            self.assertEqual(sum(impact.values()),x*y-z*w)
            if x==z:
                self.assertEqual(impact["normal_sources"],0)
            if y==w:
                self.assertEqual(impact["rewrite_sources"],0)

    def test_missing_scores_are_not_explicit_refusals(self):
        bank={}
        for m in a.METHODS:
            for t in a.TASKS:
                ok=t in a.BENIGN
                bank[m,0,t]=dict(native="W" if ok else "N",index50="correct" if ok else "missing",
                                 index_native="correct" if ok else "missing",
                                 score50=a.CUTOFF[m] if ok else None)
        for mode in ("common","native"):
            x=a.count_arrays(bank,mode,[0])[a.LITE]
            self.assertTrue(x["joint"][0])
            self.assertFalse(x["strict"][0])
            self.assertEqual(int(x["normal_total"][0]),6)
            self.assertEqual(int(x["refusal"].sum()),0)

    def test_reject_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/"rows.gz"
            with gzip.open(f,"wt") as out:
                out.write(",".join(a.FIELDS)+"\n")
            with self.assertRaises(ValueError):
                a.load(f)


if __name__=="__main__":
    unittest.main()
