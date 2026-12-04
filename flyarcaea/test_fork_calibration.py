from contextlib import redirect_stderr
from copy import deepcopy
from dataclasses import replace
import hashlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from .fork_calibration import ForkCalibration, calibrate_forks, main


def calibration():
    return ForkCalibration(1,"a"*64,2,0.5,0.3,[0.25,0.75],[0.125,0.875],0.4,
                           0.002,0.008,120,12)


def event(t, pointer, phase, x, y=0.3, surface="sky"):
    return dict(t_ms=t,contact_id=pointer,phase=phase,x=x,y=y,surface=surface)


def sample():
    events = []
    for t in (100,400):
        events.extend([
            event(t,1,"down",0.5),event(t+3,2,"down",0.5),
            event(t+8,3,"down",0.25,0.8,"floor"),event(t+24,3,"up",0.25,0.8,"floor"),
            event(t+60,1,"move",0.35),event(t+61,2,"move",0.65),
            event(t+150,1,"up",0.25),event(t+151,2,"up",0.75),
        ])
    return dict(version=1,screen_map={},events=events,report={"chart_sha256":"a"*64})


class ForkCalibrationTests(TestCase):
    def test_all_and_subset_preserve_release_and_unrelated_events(self):
        source=sample()
        original=deepcopy(source)
        result=calibrate_forks(source,calibration(),advance_ms=22,advance_pairs=[2])
        self.assertEqual(source,original)
        self.assertEqual([e["t_ms"] for e in result["events"] if e["phase"]=="down" and e["contact_id"]==1],[100,378])
        self.assertEqual([e for e in source["events"] if e["surface"]=="floor"],
                         [e for e in result["events"] if e["surface"]=="floor"])
        for e in result["events"]:
            if e["surface"]=="sky":
                self.assertEqual(e["y"],0.4)
                if e["phase"]=="up":
                    self.assertEqual(e["x"],0.125 if e["contact_id"]==1 else 0.875)
        self.assertEqual([e["t_ms"] for e in result["events"] if e["phase"]=="up"],
                         [e["t_ms"] for e in source["events"] if e["phase"]=="up"])
        second=calibrate_forks(source,calibration(),pairs=[2])
        self.assertEqual(source["events"][:8],second["events"][:8])
        with self.assertRaisesRegex(ValueError,"already"):
            calibrate_forks(second,calibration())

    def test_matching_is_strict_in_duration_gap_height_and_coordinates(self):
        for index,field,value in [(6,"t_ms",220),(1,"t_ms",112),(4,"y",0.32),(0,"x",0.49),(6,"x",0.27)]:
            source=sample()
            source["events"][index][field]=value
            source["events"].sort(key=lambda e:e["t_ms"])
            with self.subTest(index=index,field=field), self.assertRaisesRegex(ValueError,"matched"):
                calibrate_forks(source,calibration())

    def test_ambiguous_partner_or_nonfinite_values_rejected(self):
        source=sample()
        source["events"].extend([event(104,4,"down",0.5),event(251,4,"up",0.75)])
        source["events"].sort(key=lambda e:e["t_ms"])
        with self.assertRaisesRegex(ValueError,"multiple partners"):
            calibrate_forks(source,calibration())
        for value in (float("nan"),float("inf"),-1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                calibrate_forks(sample(),calibration(),advance_ms=value)
        with self.assertRaises(ValueError):
            replace(calibration(),target_y=1.1)
        with self.assertRaises(ValueError):
            replace(calibration(),source_y=float("nan"))
        with self.assertRaises(ValueError):
            replace(calibration(),position_tolerance=0.3)
        source=sample()
        source["events"][4]["x"]=0.99
        with self.assertRaisesRegex(ValueError,"coordinates"):
            calibrate_forks(source,calibration())

    def test_rejects_collision_and_invalid_subset(self):
        source=sample()
        source["events"][:0]=[event(50,1,"down",0.2),event(90,1,"up",0.2)]
        with self.assertRaisesRegex(ValueError,"same contact"):
            calibrate_forks(source,calibration(),advance_ms=22)
        for selection,leads in [([3],None),([1,1],None),([1],[2])]:
            with self.assertRaises(ValueError):
                calibrate_forks(sample(),calibration(),pairs=selection,advance_pairs=leads)

    def test_cli_verifies_chart_and_leaves_existing_output_on_error(self):
        with TemporaryDirectory() as temp:
            p=Path(temp)
            aff,source,profile,dest=(p/name for name in ("own.aff","screen.json","config.json","result.json"))
            aff.write_text("AudioOffset:0\n-\n(200,1);\n",encoding="utf-8")
            digest=hashlib.sha256(aff.read_bytes()).hexdigest()
            config=replace(calibration(),chart_sha256=digest)
            profile.write_text(json.dumps(vars(config)),encoding="utf-8")
            trace=sample()
            trace["report"]["chart_sha256"]=digest
            source.write_text(json.dumps(trace),encoding="utf-8")
            argv=[str(source),str(profile),"--out",str(dest),"--chart",str(aff),"--advance-ms","22"]
            self.assertEqual(main(argv),0)
            previous=dest.read_bytes()
            self.assertEqual(json.loads(previous)["events"],calibrate_forks(trace,config,advance_ms=22)["events"])
            aff.write_text("other",encoding="utf-8")
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(argv)
            self.assertEqual(previous,dest.read_bytes())
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                calibrate_forks(trace,calibration())
