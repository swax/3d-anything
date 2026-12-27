import json
import subprocess
import tarfile
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import support  # noqa: F401  (sets the import path)

from stereo import cloud, layout, paths

OFFER = {"id": 1, "gpu_name": "RTX 4090", "dph_total": 0.5, "cpu_cores_effective": 16,
         "inet_down_cost": 0.01, "inet_up_cost": 0.01}  # fmt: skip


def answer(stdout="", stderr="", code=0):
    done = subprocess.CompletedProcess([], code, stdout, stderr)
    return mock.patch.multiple(
        cloud, subprocess=mock.Mock(run=lambda *a, **k: done, DEVNULL=None), shutil=mock.Mock(which=lambda n: n)
    )


class Refusals(unittest.TestCase):
    """Vast's tool ends with exit code 0 whatever happened."""

    def test_a_refusal_on_stderr_is_an_error(self):
        with answer(stderr='{"error": true, "status_code": 403, "msg": "This action requires login."}'):
            with self.assertRaisesRegex(cloud.CloudError, "API key"):
                cloud.vast("show", "instances")

    def test_not_being_able_to_look_is_not_nothing_there(self):
        with answer(stdout=""), self.assertRaises(cloud.CloudError):
            cloud.instances()

    def test_a_stop_that_did_not_happen_is_an_error(self):
        with answer(stdout="no such instance"), self.assertRaises(cloud.CloudError):
            cloud.switch("stop", 7)
        with answer(stdout="stopping instance 7."):
            cloud.switch("stop", 7)

    def test_only_this_apps_machines_are_listed(self):
        both = [{"id": 1, "label": "other/film"}, {"id": 2, "label": "3d-anything/ab"}, {"id": 3, "label": None}]
        with answer(stdout=json.dumps(both)):
            self.assertEqual([i["id"] for i in cloud.instances()], [2])


class Rental(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        for target, name, value in ((cloud, "STATE", self.path), (cloud.time, "sleep", lambda s: None)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.box = cloud.Box({"token": "ab", "label": "3d-anything/ab", "id": 7, "price": 0.5, "most": 2.0,
                              "before": 0.1, "started": time.time() - 3600})  # fmt: skip
        self.box.save()
        (self.box.folder / "key").write_text("pretend")

    def test_cost_counts_traffic_and_time(self):
        self.assertAlmostEqual(self.box.spent(), 0.6, places=2)

    def test_destroy_asks_again_until_the_machine_is_gone(self):
        there = [{"id": 7, "label": "3d-anything/ab"}]
        with (
            mock.patch.object(cloud, "instances", side_effect=[there, there, []]),
            mock.patch.object(cloud, "vast") as vast,
        ):
            self.box.destroy()
        self.assertEqual(vast.call_count, 2)
        self.assertFalse((self.box.folder / "key").exists())

    def test_destroy_says_so_when_the_machine_stays(self):
        there = [{"id": 7, "label": "3d-anything/ab"}]
        with mock.patch.object(cloud, "instances", return_value=there), mock.patch.object(cloud, "vast"):
            with self.assertRaisesRegex(cloud.CloudError, "still there"):
                self.box.destroy()

    def test_a_machine_with_another_label_is_left_alone(self):
        there = [{"id": 7, "label": "3d-anything/cd"}]
        with mock.patch.object(cloud, "instances", return_value=there), mock.patch.object(cloud, "vast") as vast:
            with self.assertRaisesRegex(cloud.CloudError, "left alone"):
                self.box.destroy()
        vast.assert_not_called()

    def test_bad_machines_are_left_out_and_good_ones_preferred(self):
        for machine, good in ((1, False), (2, True)):
            cloud.Box({"token": f"m{machine}", "machine": machine, "good": good}).save()
        offers = [dict(OFFER, machine_id=m, dph_total=price) for m, price in ((1, 0.3), (3, 0.4), (2, 0.45), (4, 0.6))]
        self.assertEqual([o["machine_id"] for o in cloud.ranked(offers, "RTX_4090", cloud.Work(9000))], [2, 3, 4])

    def test_a_lost_answer_does_not_lose_the_machine(self):
        there = []

        def vast(*command):
            if command[0] == "create":
                there.append({"id": 9, "label": command[command.index("--label") + 1]})
                raise cloud.CloudError("no answer")

        with (
            mock.patch.object(cloud, "vast", vast),
            mock.patch.object(cloud, "instances", lambda: there),
            mock.patch.object(cloud, "wait_for"),
            mock.patch.object(cloud, "inspect"),
            mock.patch.object(cloud.subprocess, "run", self.make_key),
        ):
            box, _ = cloud.rent(OFFER, 2.0, cloud.Work(9000))
        self.assertEqual(box.number, 9)

    def make_key(self, command, **options):
        key = Path(command[command.index("-f") + 1])
        key.with_name("key.pub").write_text("ssh-ed25519 AAAA label\n")


class Startup(unittest.TestCase):
    def test_the_startup_script_is_filled_in(self):
        text = cloud.guard("ssh-ed25519 AAAA label", 7200.4)
        self.assertIn("-gt 7200 ]", text)
        self.assertIn("ssh-ed25519 AAAA label", text)
        self.assertNotRegex(text, "@[A-Z]+@")

    def test_the_estimate_includes_traffic(self):
        free = dict(OFFER, inet_down_cost=0, inet_up_cost=0)
        clip, film = cloud.Work(1000), cloud.Work(170000, sent=4)
        self.assertGreater(cloud.estimate(OFFER, "RTX_4090", clip)[1], cloud.estimate(free, "RTX_4090", clip)[1])
        self.assertGreater(cloud.traffic(OFFER, film), 3 * cloud.traffic(OFFER, clip) - 0.01)

    def test_a_long_film_gets_a_larger_disk(self):
        self.assertEqual(cloud.Work(9000).disk, cloud.DISK)
        self.assertGreater(cloud.Work(170000, sent=4).disk, 200)
        with mock.patch.object(cloud, "vast", return_value=[]) as vast:
            cloud.search("RTX_4090", 0.6, 260)
        self.assertIn("disk_space>=260 ", vast.call_args.args[2])
        self.assertEqual(vast.call_args.args[-1], 260)


class Results(unittest.TestCase):
    def test_a_second_copy_still_says_it_is_3d(self):
        for shape in layout.LAYOUTS.values():
            self.assertEqual(cloud.numbered(f"film{shape.suffix}.mp4", 2), f"film (2){shape.suffix}.mp4")
        self.assertEqual(cloud.numbered("film.mp4", 3), "film (3).mp4")

    def test_options_that_cannot_work_are_refused_before_anything_is_rented(self):
        for options, name in ((["-o", "elsewhere.mp4"], "--output"), (["--close-ups"], "--close-ups")):
            with tempfile.TemporaryDirectory() as folder, mock.patch.object(cloud, "vast") as vast:
                args = cloud.parser().parse_args(["run", str(Path(folder) / "film.mkv")])
                args.options = options
                with self.assertRaisesRegex(cloud.CloudError, name):
                    cloud.run(args)
            vast.assert_not_called()


class Package(unittest.TestCase):
    def test_code_goes_and_videos_stay(self):
        with tempfile.TemporaryDirectory() as folder:
            apps = {}
            for name in ("upscale-anything", "3d-anything"):
                root = apps[name] = Path(folder) / name
                (root / "output").mkdir(parents=True)
                (root / ".gitignore").write_text("output/\n")
                (root / "run.sh").write_bytes(b"echo\r\n")
                (root / "output" / "film.mp4").write_text("private")
                subprocess.run(["git", "init", "-q", str(root)], check=True)
            target = Path(folder) / "code.tar.gz"
            with mock.patch.multiple(paths, ROOT=apps["3d-anything"], UPSCALER=apps["upscale-anything"]):
                cloud.pack(target)
            with tarfile.open(target) as tar:
                names = tar.getnames()
                self.assertEqual(tar.extractfile("3d-anything/run.sh").read(), b"echo\n")
        self.assertEqual(sorted(names), sorted(f"{app}/{file}" for app in apps for file in (".gitignore", "run.sh")))


if __name__ == "__main__":
    unittest.main()
