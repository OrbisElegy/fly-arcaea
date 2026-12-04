import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from .aff_export import SONGLIST, export


class InstalledChartExportTest(unittest.TestCase):
    def test_split_metadata_plus_rating_and_audio_override(self):
        data = b"AudioOffset:-31\r\n-\r\n(1234,1);"
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            base, split = root / "base.apk", root / "extra.apk"
            with ZipFile(base, "w") as z:
                song = {"id": "demo", "title_localized": {"en": "Demo"},
                        "difficulties": [{"ratingClass": 2, "rating": 7, "ratingPlus": True,
                                          "audioOverride": True}]}
                z.writestr(SONGLIST, json.dumps({"songs": [song]}))
            with ZipFile(split, "w") as z:
                z.writestr("assets/songs/dl_demo/2.aff", data)
                z.writestr("assets/songs/dl_demo/2.ogg", b"OggSchart music")
                z.writestr("assets/songs/dl_demo/base.ogg", b"OggSbase music")
                z.writestr("assets/songs/dl_demo/1.aff", b"\xffbinary")
                z.writestr("assets/songs/tutorial/0.aff", data)
                z.writestr("assets/songs/tutorial/preview.ogg", b"OggSpreview")
            out = root / "exported"
            result = export([(base, {}), (split, {})], {"kind": "fixture"}, out, ["demo:2"])
            selected, tutorial = result["charts"]
            self.assertEqual(result["songlist_count"], 1)
            self.assertEqual(len(result["skipped"]), 1)
            self.assertEqual(selected["display_level"], "7+")
            self.assertEqual(selected["audio_offset_ms"], -31)
            self.assertEqual(selected["chart"]["archive_index"], 1)
            self.assertEqual(selected["chart"]["sha256"], hashlib.sha256(data).hexdigest())
            self.assertEqual((out / "demo/2.aff").read_bytes(), data)
            self.assertEqual((out / "demo/2.ogg").read_bytes(), b"OggSchart music")
            self.assertIsNone(tutorial["title"])
            self.assertIsNone(tutorial["full_audio"])
            self.assertFalse((out / "tutorial/0.aff").exists())
            self.assertEqual(json.loads((out/"demo/2.json").read_text())["source"]["kind"], "fixture")
            with self.assertRaisesRegex(ValueError, "no plaintext"):
                export([(base, {}), (split, {})], {}, out, ["demo:1"])

    def test_downloaded_charts_merge_by_song_and_difficulty(self):
        old = b"AudioOffset:0\n-\n(100,1);"
        revised = b"AudioOffset:-2\n-\n(105,1);"
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            base = root / "base.apk"
            song = dict(id="demo", title_localized={"en": "Demo"}, difficulties=[
                dict(ratingClass=2, rating=9, ratingPlus=True),
                dict(ratingClass=4, rating=10, ratingPlus=True),
            ])
            with ZipFile(base, "w") as archive:
                archive.writestr(SONGLIST, json.dumps(dict(songs=[song])))
                archive.writestr("assets/songs/demo/0.aff", old)
                archive.writestr("assets/songs/demo/2.aff", old)
            result = export([(base, {})], {}, root / "out", all_charts=True, downloads={
                "demo_0": old, "demo_2": revised, "demo_4": old, "misc_0": b"data",
            })
            self.assertEqual(len(result["charts"]), 3)
            self.assertEqual(len(result["skipped"]), 1)
            source = result["source"]["downloaded_charts"]
            self.assertEqual(source["identical_installed"], ["demo:0"])
            self.assertEqual(source["revised_installed"][0]["key"], "demo:2")
            self.assertEqual((root / "out/demo/2.aff").read_bytes(), revised)
            chart = next(row for row in result["charts"] if row["rating_class"] == 4)
            self.assertEqual((chart["difficulty_class"], chart["display_level"]), ("ETR", "10+"))
            self.assertEqual(chart["chart"]["source_kind"], "adb-download")


if __name__ == "__main__":
    unittest.main()
