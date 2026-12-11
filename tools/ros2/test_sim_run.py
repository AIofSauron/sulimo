#!/usr/bin/env python3
"""sim_run.py: camera.mkv carries each picture at its own stamp, at the board's encoder settings,
and the replay case comes out of the run's own argv.

    python3 -s tools/ros2/test_sim_run.py      (WSL / Linux: ffmpeg, ffprobe, cv2)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim_run  # noqa: E402

HAVE_FFMPEG = shutil.which("ffmpeg") and shutil.which("ffprobe")


def _probe(mkv, entries, what="stream"):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", f"{what}={entries}",
                        "-of", "csv=p=0", mkv], capture_output=True, text=True, check=True)
    return [ln for ln in r.stdout.split("\n") if ln]


@unittest.skipUnless(HAVE_FFMPEG, "needs ffmpeg and ffprobe")
class Mkv(unittest.TestCase):
    N = 65
    # irregular stamps, as the relay's are: 33.3 ms with a dropped frame at 20 and jitter of 0.4 ms;
    # the first at a session time far from 0
    STAMPS = [5160.0 + k / 30.0 + (k >= 20) / 30.0 + (0.0004 if k % 3 == 0 else 0.0) for k in range(N)]

    @classmethod
    def setUpClass(cls):
        import cv2
        import numpy as np
        cls.tmp = tempfile.mkdtemp()
        frames = os.path.join(cls.tmp, "frames")
        os.makedirs(frames)
        cls.frames = []
        for k, t in enumerate(cls.STAMPS):
            img = np.zeros((sim_run.HEIGHT, sim_run.WIDTH, 3), np.uint8)
            img[:, :] = (40, 80, 120)
            cv2.rectangle(img, (100 + 20 * k, 300), (400 + 20 * k, 700), (0, 0, 255), -1)   # moves 20 px a frame
            p = os.path.join(frames, f"f{k:06d}_sim{k * 33333333}_t{int(round(t * 1e9))}.png")
            cv2.imwrite(p, img)
        cls.frames = sim_run.frames_of(frames)
        work = os.path.join(cls.tmp, "work")
        os.makedirs(work)
        cls.mkv = os.path.join(cls.tmp, "camera.mkv")
        sim_run.encode(cls.frames, cls.mkv, work)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_pts_are_the_stamps(self):
        pts = sim_run.file_pts(self.mkv)
        want = [round((t - self.STAMPS[0]) * 1000.0) / 1000.0 for t in self.STAMPS]
        self.assertEqual(len(pts), self.N)
        worst = max(abs(a - b) for a, b in zip(pts, want))
        self.assertLess(worst, 1e-9, f"PTS off the ms-rounded stamps by {worst * 1e3:.3f} ms")
        self.assertAlmostEqual(pts[20] - pts[19], 0.067, places=6)      # the dropped frame shows

    def test_board_encoder(self):
        s = dict(ln.split("=", 1) for ln in subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", self.mkv],
            capture_output=True, text=True, check=True).stdout.split("\n") if "=" in ln)
        got = {k: s[k] for k in ("codec_name", "profile", "level", "pix_fmt", "has_b_frames", "refs", "width",
                                 "height", "time_base")}
        self.assertEqual(got, {"codec_name": "h264", "profile": "Constrained Baseline", "level": "40",
                               "pix_fmt": "yuv420p", "has_b_frames": "0", "refs": "1", "width": "1920",
                               "height": "1080", "time_base": "1/1000"})        # 0185's camera.mkv
        keys = [i for i, f in enumerate(_probe(self.mkv, "flags", "packet")) if f.startswith("K")]
        self.assertEqual(keys, [0, 30, 60])                                  # an IDR every 30 frames

    def test_decodes_in_order(self):
        import cv2
        cap = cv2.VideoCapture(self.mkv)
        xs = []
        while True:
            ok, img = cap.read()
            if not ok:
                break
            red = (img[500, :, 2] > 200) & (img[500, :, 0] < 60)
            xs.append(int(red.argmax()))
        self.assertEqual(len(xs), self.N)
        # the rectangle's left edge, 100 + 20 k, to within the codec's 2 px
        worst = max(abs(x - (100 + 20 * k)) for k, x in enumerate(xs))
        self.assertLessEqual(worst, 2, f"frame order or content: worst {worst} px")


class Case(unittest.TestCase):
    def test_case_from_argv(self):
        tmp = tempfile.mkdtemp()
        try:
            run = os.path.join(tmp, "gazebo", "9007_sim_x")
            os.makedirs(os.path.join(run, "csv"))
            json.dump({"argv": ["--drone", "gollum", "--fake", "--profile", "gazebo", "--course-stop-after-gate",
                                "gate_1", "--runs-dir", "/x/y"], "video": {"first_frame": 0}},
                      open(os.path.join(run, "meta.json"), "w"))
            with open(os.path.join(run, "csv", "assoc.csv"), "w") as fh:
                fh.write("t_mono_s,det_ms\n1,10\n2,16\n3,40\n4,\n")
            c = sim_run.replay_case(run)
            self.assertEqual(c["run"], "gazebo/9007_sim_x")
            self.assertEqual(c["args"], ["--drone", "gollum", "--profile", "course_0185", "--camera-pitch", "file",
                                         "--hover-alt", "1.35", "--course-stop-after-gate", "gate_1",
                                         "--native-cuda", "allow"])
            self.assertEqual(c["detector"], {"latency_ms": 16.0, "startup_ms": 0.0})
            self.assertEqual(c["video"], {"first_frame": 0})
            self.assertEqual(c["fc"]["box_ids"], [0, 1, 2, 50, 13])
        finally:
            shutil.rmtree(tmp)

    def test_low_number_refused(self):
        self.assertEqual(sim_run.next_number("/nonexistent/dir"), 9001)


if __name__ == "__main__":
    unittest.main(verbosity=2)
