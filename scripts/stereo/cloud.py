"""Rent a GPU on Vast.ai, make videos 3D there, bring them home and end the rental.

Vast's own command-line tool holds the API key; nothing here reads it. Each rental gets its own
SSH key and a label, and this only ever touches machines that carry the label it gave them.
"""

import argparse
import hashlib
import io
import json
import math
import os
import secrets
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path

from . import layout, media, paths

HOME = "/workspace"  # on the rented machine
STATE = paths.WORK / "cloud"
LABEL = "3d-anything/"
IMAGE = "nvidia/cuda:13.2.0-base-ubuntu24.04"
DISK = 80  # GB, the least to rent
INSTALLED = 35  # GB: the system, both apps and their models
# GB a frame, at 3K on a grainy film. The disk is fullest while the finished parts are joined: it holds the
# upscaled file, the depth and the 3D video twice.
KEPT = 0.0013
RESULT = 0.0003
# PyTorch's build needs CUDA 13.2. Hugging Face, where the models are, is blocked in CN and HK.
QUERY = (
    "gpu_name={gpu} num_gpus=1 verified=true rentable=true cuda_vers>=13.2 reliability>=0.98 cpu_cores_effective>=12 "
    "cpu_ram>=31 disk_space>={disk} inet_down>=500 inet_up>=300 geolocation notin [CN,HK]"
)
SPEED_TEST = (
    "https://huggingface.co/ruchangyao/FlashVSR_plus/resolve/1168fe35adad72cd7d4d51a0289591d6b0186f3e/TCDecoder.ckpt"
)
SLOWEST = 15e6  # bytes a second from Hugging Face
SETUP = 15 * 60  # seconds
# Seconds a frame, upscaling included. The 4090 is measured on a full video, the others are guesses from it.
PER_FRAME = {"RTX_4090": 0.55, "RTX_5090": 0.45, "RTX_3090": 1.1}
MARGIN = 1.6  # how much longer than the estimate a job may take before it is refused
TRAFFIC = 18  # GB down: packages and models; the videos and results come on top
TRIES = 3  # machines that turn out bad before giving up
LOST = 15 * 60  # seconds without an answer before giving up on a connection


class CloudError(RuntimeError):
    pass


@dataclass(frozen=True)
class Work:
    """How much there is to do, which sets the time, the disk and the traffic."""

    frames: int
    sent: float = 0.0  # GB of videos

    @property
    def disk(self):
        return max(DISK, math.ceil(INSTALLED + self.sent + self.frames * KEPT))


def say(text):
    print(text, flush=True)


# Vast


def vast(*command):
    """Run Vast's tool and return its answer. Answers can hold a machine's key: never print one whole."""
    home = Path.home() / ".local" / "bin" / ("vastai.exe" if os.name == "nt" else "vastai")
    tool = shutil.which("vastai") or (str(home) if home.is_file() else None)
    if not tool:
        raise CloudError("Vast's tool is missing. Install it with: python -m uv tool install vastai")
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    done = subprocess.run([tool, *map(str, command), "--raw"], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=env, stdin=subprocess.DEVNULL, timeout=120)  # fmt: skip
    said = [parsed(done.stdout), parsed(done.stderr)]
    for answer in said:  # a refusal comes on stderr, with an exit code that says all is well
        if isinstance(answer, dict) and answer.get("error"):
            if answer.get("status_code") in (401, 403):
                raise CloudError("Vast has no valid API key here. Run: python -m uv tool run vastai set api-key")
            raise CloudError(f"Vast refused {command[0]} {command[1]}: {answer.get('msg') or answer['error']}")
    if done.returncode:
        raise CloudError(f"Vast refused {command[0]} {command[1]}: {done.stderr.strip()[-300:]}")
    return said[0]


def parsed(text):
    try:
        return json.loads(text)
    except ValueError:
        return text.strip()


def switch(change, number):
    """Stop or start a machine. Vast answers in words, and in other words when it won't."""
    answer = str(vast(change, "instance", number))
    if f"ing instance {number}" not in answer:
        raise CloudError(f"Vast did not {change} machine {number}: {answer[:200]}")


def instances():
    """This app's machines on the account. Others can be there, and are none of its business."""
    found = vast("show", "instances")
    if not isinstance(found, list):  # never take "could not look" for "nothing there": it would leave a bill running
        raise CloudError("Vast did not list the machines")
    return [i for i in found if (i.get("label") or "").startswith(LABEL)]


def find(number):
    return next((i for i in instances() if i["id"] == number), None)


def search(gpu, highest, disk=DISK):
    found = vast("search", "offers", QUERY.format(gpu=gpu, disk=disk), "-o", "dph_total", "--storage", disk)
    if not isinstance(found, list):
        raise CloudError("Vast did not answer the search")
    return sorted((o for o in found if o["dph_total"] <= highest), key=lambda o: o["dph_total"])


def traffic(offer, work):
    """Dollars for what goes in and out. Some machines charge ten times what others do."""
    down, up = TRAFFIC + work.sent, 1 + work.frames * RESULT
    return down * offer.get("inet_down_cost", 0) + up * offer.get("inet_up_cost", 0)


def estimate(offer, gpu, work):
    """Seconds, and dollars with traffic, for a job on an offer."""
    seconds = SETUP + work.frames * PER_FRAME[gpu]
    return seconds, seconds / 3600 * offer["dph_total"] + traffic(offer, work)


def experience():
    """What earlier rentals showed, by machine: True when it was good, False when it was not."""
    seen = {}
    for file in sorted(STATE.glob("*/state.json"), key=lambda f: f.stat().st_mtime):
        state = json.loads(file.read_text(encoding="utf-8"))
        if state.get("machine") and "good" in state:
            seen[state["machine"]] = state["good"]
    return seen


def ranked(offers, gpu, work):
    """Cheapest first, but a machine that worked before is worth a fifth more, and a bad one is left out.

    A listing says little: one promised a fast line and downloaded at 2 MB/s, and another never started.
    """
    seen = experience()
    offers = [o for o in offers if seen.get(o.get("machine_id")) is not False]
    return sorted(offers, key=lambda o: estimate(o, gpu, work)[1] * (0.8 if seen.get(o.get("machine_id")) else 1))


def describe(offer):
    return (
        f"offer {offer['id']}: {offer['gpu_name']}, ${offer['dph_total']:.2f}/hour, "
        f"{offer['cpu_cores_effective']:.0f} cores, {offer.get('geolocation') or 'location unknown'}"
    )


# A rental

SSH = """Host *
  IdentityFile "{folder}/key"
  UserKnownHostsFile "{folder}/known_hosts"
  IdentitiesOnly yes
  BatchMode yes
  StrictHostKeyChecking accept-new
  ConnectTimeout 15
  ServerAliveInterval 15
  ServerAliveCountMax 4
  LogLevel ERROR
"""


def program(name):
    """Windows' own SSH, which reads its own keys and paths whatever terminal this was started from."""
    own = Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32" / "OpenSSH" / f"{name}.exe"
    found = str(own) if os.name == "nt" and own.is_file() else shutil.which(name)
    if not found:
        raise CloudError(f"{name} is missing. Install OpenSSH")
    return found


class Box:
    """One rented machine. What it takes to find it again is in work/cloud/<token>/state.json."""

    def __init__(self, state):
        self.state, self.folder = state, STATE / state["token"]
        self.turn = 0  # which of the machine's addresses to use

    @classmethod
    def load(cls, folder):
        return cls(json.loads((folder / "state.json").read_text(encoding="utf-8")))

    def save(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        temporary = self.folder / "state.tmp"
        temporary.write_text(json.dumps(self.state, indent=1), encoding="utf-8")
        os.replace(temporary, self.folder / "state.json")

    @property
    def number(self):
        return self.state["id"]

    def spent(self, until=None):
        """Dollars so far: traffic, runs before the last stop, and the time since the last start."""
        hours = ((until or time.time()) - self.state["started"]) / 3600
        return self.state["before"] + hours * self.state["price"]

    def locate(self):
        """Look up where the machine answers: its own address first, then Vast's relay."""
        info = find(self.number)
        if not info:
            raise CloudError(f"Machine {self.number} is gone from Vast")
        found, port = [], (info.get("ports") or {}).get("22/tcp")
        if port and info.get("public_ipaddr"):
            found.append([info["public_ipaddr"].strip(), int(port[0]["HostPort"])])
        if info.get("ssh_host") and info.get("ssh_port"):
            found.append([info["ssh_host"], int(info["ssh_port"])])
        self.state["addresses"] = found
        self.save()
        return info.get("actual_status")

    def command(self, script):
        addresses = self.state.get("addresses")
        if not addresses:
            raise CloudError(f"Machine {self.number} has no address yet")
        host, port = addresses[self.turn % len(addresses)]
        # In a file, because SSH programs disagree about quotes on their command line.
        config = self.folder / "ssh_config"
        if not config.is_file():
            config.write_text(SSH.format(folder=self.folder.as_posix()), encoding="utf-8", newline="\n")
        return [program("ssh"), "-F", config.as_posix(), "-p", str(port), f"root@{host}", script]

    def ask(self, script, timeout=60, **pipes):
        """Run a script there and return what it printed, as bytes."""
        try:
            done = subprocess.run(
                self.command(script), stderr=subprocess.PIPE, timeout=timeout,
                **{"stdin": subprocess.DEVNULL, "stdout": subprocess.PIPE, **pipes},
            )  # fmt: skip
        except subprocess.TimeoutExpired:
            self.turn += 1
            raise CloudError("no answer") from None
        if done.returncode == 255:  # ssh's own failure: try the other address next time
            self.turn += 1
        if done.returncode:
            raise CloudError(done.stderr.decode(errors="replace").strip()[-500:] or f"exit code {done.returncode}")
        return done.stdout

    def retry(self, step, label, tries=5):
        for attempt in range(tries):
            try:
                return step()
            except CloudError as error:
                if attempt == tries - 1:
                    raise CloudError(f"{label}: {error}") from None
                time.sleep(3 * (attempt + 1))

    def send(self, local, remote):
        want, name = sha256(local), shlex.quote(f"{HOME}/{remote}")

        def step():
            with open(local, "rb") as file:
                got = self.ask(f"cat > {name}.part && sha256sum < {name}.part", timeout=3 * 3600, stdin=file)
            if got.split()[0].decode() != want:
                raise CloudError("it arrived damaged")
            self.ask(f"mv {name}.part {name}")

        self.retry(step, f"Sending {Path(local).name}")

    def fetch(self, remote, want, local):
        """Bring a file home, going on where a broken download stopped."""
        name, part = shlex.quote(f"{HOME}/{remote}"), local.with_name(local.name + ".part")

        def step():
            have = part.stat().st_size if part.is_file() else 0
            with open(part, "ab") as file:
                self.ask(f"tail -c +{have + 1} {name}", timeout=3 * 3600, stdout=file)
            if sha256(part) != want:
                part.unlink()
                raise CloudError("it arrived damaged")

        self.retry(step, f"Fetching {local.name}")
        os.replace(part, local)

    def _still_ours(self):
        info = find(self.number)
        if info and info["label"] != self.state["label"]:
            raise CloudError(f"Machine {self.number} is labeled {info['label']}, not {self.state['label']}: left alone")
        return info

    def stop(self):
        if self._still_ours():
            switch("stop", self.number)

    def destroy(self):
        """End the rental, and make sure it ended."""
        for wait in (3, 10, 30, 60):
            if not self._still_ours():
                break
            vast("destroy", "instance", self.number, "-y")
            time.sleep(wait)
        else:
            if self._still_ours():
                raise CloudError(f"Machine {self.number} is still there. End it at https://cloud.vast.ai/instances/")
        if "ended" not in self.state:
            self.state.update(ended=time.time(), cost=round(self.spent(), 2))
            self.save()
        (self.folder / "key").unlink(missing_ok=True)
        say(f"Rental {self.number} ended. It cost about ${self.state['cost']:.2f}")


def sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def pack(target):
    """Both apps' code as it is now, uncommitted changes included, without videos or models."""

    def listed(folder, *more):
        out = subprocess.run(["git", "-C", str(folder), "ls-files", "-z", *more], capture_output=True, check=True)
        return [name for name in out.stdout.decode().split("\0") if name]

    with tarfile.open(target, "w:gz", compresslevel=6) as tar:
        for name, root in (("upscale-anything", paths.UPSCALER), ("3d-anything", paths.ROOT)):
            if not (root / ".git").exists():
                raise CloudError(f"No checkout of {name} at {root}")
            files = [root / f for f in listed(root, "--cached", "--others", "--exclude-standard")]
            for module in (f for f in files if f.is_dir()):  # a submodule is listed as its folder
                inside = listed(module)
                if not inside:
                    raise CloudError(f"{module} is empty (run scripts/setup.py)")
                files += [module / f for f in inside]
            for file in files:
                if not file.is_file():
                    continue
                data = file.read_bytes()
                if file.suffix == ".sh":
                    data = data.replace(b"\r\n", b"\n")
                entry = tarfile.TarInfo(f"{name}/{file.relative_to(root).as_posix()}")
                entry.size, entry.mode, entry.mtime = len(data), 0o644, int(file.stat().st_mtime)
                tar.addfile(entry, io.BytesIO(data))


def guard(key, seconds):
    text = (paths.ROOT / "scripts" / "cloud_guard.sh").read_text(encoding="utf-8")
    for name, value in (("HOME", HOME), ("KEY", key), ("SECONDS", str(int(seconds)))):
        text = text.replace(f"@{name}@", value)
    if len(text) > 4000:
        raise CloudError("The startup script is over Vast's limit of about 4 KB")
    return text


def rent(offer, most, work):
    """Rent an offer. Returns the machine once it proves good, or None, and what a bad one cost."""
    token, before = secrets.token_hex(4), traffic(offer, work)
    box = Box({"token": token, "label": LABEL + token, "machine": offer.get("machine_id"),
               "price": offer["dph_total"], "most": most, "before": before, "started": time.time()})  # fmt: skip
    box.folder.mkdir(parents=True)
    subprocess.run([program("ssh-keygen"), "-q", "-t", "ed25519", "-N", "", "-C", box.state["label"],
                    "-f", str(box.folder / "key")], check=True, stdin=subprocess.DEVNULL)  # fmt: skip
    key = (box.folder / "key.pub").read_text(encoding="utf-8").strip()
    startup = box.folder / "startup.sh"
    startup.write_text(guard(key, (most - before) / offer["dph_total"] * 3600), encoding="utf-8", newline="\n")
    try:
        answer = vast("create", "instance", offer["id"], "--image", IMAGE, "--disk", work.disk, "--ssh", "--direct",
                      "--label", box.state["label"], "--env", "-e NVIDIA_DRIVER_CAPABILITIES=all",
                      "--onstart", startup, "--cancel-unavail")  # fmt: skip
        box.state["id"] = answer.get("new_contract") if isinstance(answer, dict) else None
    except (CloudError, subprocess.TimeoutExpired) as error:
        say(f"  Not rented: {error}")
    # The answer can get lost after the machine was rented, so the label has the last word.
    if not box.state.get("id"):
        mine = [i for i in instances() if i["label"] == box.state["label"]]
        if not mine:
            say("  Someone else was faster, or the machine is gone")
            shutil.rmtree(box.folder)
            return None, 0
        box.state["id"] = mine[0]["id"]
    box.save()
    say(f"  Rented machine {box.number}. Waiting for it to start")
    try:
        try:
            vast("attach", "ssh", box.number, key)
        except CloudError:
            pass  # the startup script adds the key too
        wait_for(box)
        inspect(box)
        box.state["good"] = True
        box.save()
        return box, 0
    except CloudError as error:
        say(f"  Not good enough: {error}")
        box.state["good"] = False
        box.destroy()
        return None, box.state["cost"]
    except BaseException:
        box.destroy()
        raise


def wait_for(box, limit=6 * 60):
    began, last = time.time(), "no answer"
    while time.time() - began < limit:
        if box.locate() == "running" and box.state["addresses"]:
            try:
                box.ask(f"test -f {HOME}/guard.log", timeout=30)
                return
            except CloudError as error:
                last = error
        time.sleep(8)
    raise CloudError(f"it did not start within {limit // 60} minutes ({last})")


def inspect(box):
    """The guard must be able to stop the machine, and the models must arrive in reasonable time."""
    guarding = box.retry(lambda: box.ask(f"sleep 3; cat {HOME}/guard.log"), "Asking for the guard").decode()
    if not guarding.startswith("armed"):
        raise CloudError(f"it can't stop itself ({guarding.strip()[:200] or 'no guard'})")
    test = f"curl -sL -o /dev/null -m 20 -w '%{{speed_download}}' {SPEED_TEST}"
    speed = float(box.ask(f"nvidia-smi -L > /dev/null && {{ {test} || true; }}", timeout=60).split()[-1])
    if speed < SLOWEST:
        raise CloudError(f"it downloads at only {speed / 1e6:.0f} MB/s")
    say(f"  It works, stops itself at the spending limit, and downloads at {speed / 1e6:.0f} MB/s")


def load(box, videos, options):
    """Send the code and start setup, and send the videos while that runs."""
    package = box.folder / "code.tar.gz"
    pack(package)
    box.send(package, "code.tar.gz")
    package.unlink()
    lists = {"videos.txt": [v.name for v in videos], "options.txt": options}
    for name, lines in lists.items():
        (box.folder / name).write_text("".join(f"{line}\n" for line in lines), encoding="utf-8", newline="\n")
        box.send(box.folder / name, name)
    start = "setsid nohup bash box.sh > log 2>&1 < /dev/null & echo $! > job.pid"
    unpack = "mkdir -p in && tar xzf code.tar.gz && cp 3d-anything/scripts/cloud_box.sh box.sh"
    box.ask(f"cd {HOME} && {unpack} && {{ {start}; }}")
    for video in videos:
        say(f"  Sending {video.name} ({video.stat().st_size / 1e6:.0f} MB)")
        box.send(video, f"in/{video.name}")
    box.ask(f"touch {HOME}/ready")
    box.state["loaded"] = True
    box.save()


def follow(box, every=20):
    """Pass on the machine's progress until its job ends, and return its exit code."""
    log, heard, shown = box.folder / "log.txt", time.time(), 0.0
    while True:
        have = log.stat().st_size if log.is_file() else 0
        try:
            answer = box.ask(f"cd {HOME} && touch seen && echo $(cat exit 2> /dev/null) && tail -c +{have + 1} log")
        except CloudError as error:
            if time.time() - heard > LOST:
                raise CloudError(f"no contact for {LOST // 60} minutes ({error})") from None
            try:
                if box.locate() in ("exited", "stopped"):
                    raise SystemExit(f"Machine {box.number} stopped. {after(box)}")
            except CloudError:
                pass  # this computer may be offline
            time.sleep(every)
            continue
        heard = box.state["heard"] = time.time()
        box.save()
        code, _, text = answer.partition(b"\n")
        with open(log, "ab") as file:
            file.write(text)
        lines = [line for line in text.decode(errors="replace").splitlines() if line.strip()]
        progress = [line for line in lines if " frames, " in line or line.strip().endswith(" frames")]
        for line in lines:
            if line not in progress:
                say(line)
        if progress and heard - shown > 60:
            say(f"{progress[-1]}   (${box.spent():.2f} so far)")
            shown = heard
        if code.strip():
            return int(code)
        if box.spent() > box.state["most"]:
            box.stop()
            raise SystemExit(
                f"Stopped at the ${box.state['most']:.2f} limit. {after(box, ' --max-cost with a higher limit')}"
            )
        time.sleep(every)


def after(box, more=""):
    here = f"python scripts/cloud.py {{}} {box.number}"
    return (
        f"Its disk still holds the work and costs a little. Go on with: {here.format('resume')}{more}, "
        f"or end the rental with: {here.format('destroy')}"
    )


def collect(box):
    """Fetch the finished files, each checked against the machine's own hash."""
    listing = box.retry(lambda: box.ask(f"cat {HOME}/results.txt 2> /dev/null || true"), "Listing the results")
    fetched = []
    for line in listing.decode().splitlines():
        line = line.lstrip("\\")
        want, name = line[:64], Path(line[66:]).name
        paths.OUTPUT.mkdir(parents=True, exist_ok=True)
        target, number = paths.OUTPUT / name, 2
        while target.exists() and sha256(target) != want:
            target = paths.OUTPUT / numbered(name, number)
            number += 1
        if not target.exists():
            say(f"Fetching {target.name}")
            box.fetch(f"out/{name}", want, target)
        fetched.append(target)
    return fetched


def numbered(name, number):
    """Another name for a result. The part that tells players it is 3D has to stay last."""
    path = Path(name)
    endings = sorted((shape.suffix for shape in layout.LAYOUTS.values()), key=len, reverse=True)
    ending = next((e for e in endings if path.stem.endswith(e)), "")
    return f"{path.stem.removesuffix(ending)} ({number}){ending}{path.suffix}"


def finish(box):
    """Follow a loaded machine to the end, bring its work home and end the rental."""
    try:
        code = follow(box)
        fetched = collect(box)
    except (CloudError, KeyboardInterrupt) as error:
        reason = "Interrupted" if isinstance(error, KeyboardInterrupt) else f"Lost the machine: {error}"
        sys.exit(
            f"{reason}. It goes on alone, and stops itself at the limit or half an hour after it is done. {after(box)}"
        )
    box.destroy()
    for file in fetched:
        say(f"Finished: {file}")
    if code:
        sys.exit(f"The job failed. Its log: {box.folder / 'log.txt'}")


# Commands


def run(args):
    videos = [Path(v).resolve() for v in args.video]
    names = [v.name for v in videos]
    if len(set(names)) < len(names):
        raise CloudError("Two of the videos have the same name")
    if any(o.startswith(("-o", "--o")) for o in args.options):
        raise CloudError("--output doesn't work here: results come back to output/ under their usual names")
    if any(o.startswith("--c") for o in args.options):
        raise CloudError("--close-ups doesn't work here: its networks stay on this computer")
    options = ["--upscale", *args.options] if not args.no_upscale else args.options
    frames = 0
    for video in videos:
        found = media.probe(video)
        seconds = min(found.duration, args.duration or found.duration)
        frames += round(seconds * found.rate)
    options += ["--duration", f"{args.duration:g}"] if args.duration else []
    work = Work(frames, sum(v.stat().st_size for v in videos) / 1e9)
    for left in instances():
        say(f"Still rented from an earlier run: machine {left['id']} ({left.get('actual_status')})")
    offers = candidates(args, work)
    if not offers:
        raise CloudError("No machine fits right now. Try a higher --max-price or another --gpu")
    seconds, cost = estimate(offers[0], args.gpu, work)
    say(f"{len(videos)} video(s), {frames} frames. Best {describe(offers[0])}")
    say(f"About {seconds / 3600:.1f} hours and ${cost:.2f} with traffic and {work.disk} GB of disk.")
    say(f"The limit is ${args.max_cost:.2f}.")
    if cost * MARGIN > args.max_cost:
        raise CloudError("That is too close to the limit. Raise --max-cost or send less")
    credit = float(vast("show", "user").get("credit") or 0)
    if credit < args.max_cost:
        raise CloudError(f"The Vast account has ${credit:.2f}, less than --max-cost. Add credit or lower the limit")
    if not args.yes:
        try:
            agreed = input("Rent it? [y/N] ").strip().lower() in ("y", "yes")
        except EOFError:  # nobody there to ask
            agreed = False
        if not agreed:
            return say("Nothing rented. Add --yes to rent without being asked.")
    left, tried, bad, box = args.max_cost, set(), 0, None
    while offers and not box and bad < TRIES:
        offer = offers[0]
        if estimate(offer, args.gpu, work)[1] * MARGIN > left:
            raise CloudError(f"Only ${left:.2f} of the limit is left after machines that did not work out")
        say(f"Renting {describe(offer)}")
        box, used = rent(offer, left, work)
        left, bad = left - used, bad + bool(used)
        tried.add(offer["id"])
        if not box:  # the list is minutes old by now, and the best offers go first
            offers = [o for o in candidates(args, work) if o["id"] not in tried]
    if not box:
        raise CloudError("No machine worked out. Try again in a few minutes")
    try:
        load(box, videos, options)
    except BaseException:
        box.destroy()
        raise
    finish(box)


def candidates(args, work):
    offers = search(args.gpu, args.max_price, work.disk)
    return [o for o in offers if o["id"] == args.offer] if args.offer else ranked(offers, args.gpu, work)


def known(number):
    for file in STATE.glob("*/state.json"):
        box = Box.load(file.parent)
        if box.state.get("id") == number:
            return box
    raise CloudError(f"This computer has no record of renting machine {number}")


def resume(args):
    box = known(args.id)
    if not box.state.get("loaded"):
        raise CloudError("Its videos never arrived in full. End it with destroy and run again")
    box.state["most"] = args.max_cost or box.state["most"]
    if box.locate() != "running":
        # It stopped at some time after it was last heard from, half an hour later at most if it was idle.
        box.state["before"] = box.spent(min(time.time(), box.state.get("heard", time.time()) + 1800))
        box.state["started"] = time.time()
        box.save()
        if box.spent() >= box.state["most"]:
            raise CloudError(f"It has used about ${box.spent():.2f}. Give it a higher --max-cost to go on")
        say("Starting the machine again. This waits while someone else rents its GPU")
        switch("start", box.number)
        wait_for(box, 30 * 60)
        # A finished job left its exit code. An unfinished one goes on from its saved parts.
        start = "setsid nohup bash box.sh >> log 2>&1 < /dev/null & echo $! > job.pid"
        box.ask(f"cd {HOME} && {{ [ -s exit ] || {{ {start}; }}; }}")
    finish(box)


def boxes(args):
    found = instances()
    for i in found:
        say(
            f"{i['id']}: {i.get('gpu_name')}, {i.get('actual_status')}, ${i.get('dph_total', 0):.2f}/hour, {i['label']}"
        )
    if not found:
        say("Nothing is rented.")


def offers(args):
    for offer in search(args.gpu, args.max_price)[: args.top]:
        say(describe(offer))


def parser():
    p = argparse.ArgumentParser(description="Make videos 3D on a rented Vast.ai machine.")
    commands = p.add_subparsers(dest="command", required=True)

    def add(name, action, text):
        c = commands.add_parser(name, help=text, description=text)
        c.set_defaults(action=action)
        return c

    r = add("run", run, "Rent a machine, make the videos 3D there, fetch them and end the rental.")
    r.add_argument("video", nargs="+", help="video files; put options for 3d_anything.py last, after --")
    r.add_argument("--max-cost", type=float, default=2.0, help="stop at this many dollars of machine time; default 2")
    r.add_argument("--offer", type=int, help="rent this offer instead of the cheapest")
    r.add_argument("--duration", type=float, default=0.0, help="only this many seconds from the start of each video")
    r.add_argument("--no-upscale", action="store_true", help="the videos are large enough already")
    r.add_argument("--yes", action="store_true", help="rent without asking")
    o = add("offers", offers, "List the machines that fit, cheapest first.")
    o.add_argument("--top", type=int, default=8)
    for c in (r, o):
        c.add_argument("--gpu", choices=list(PER_FRAME), default="RTX_4090")
        c.add_argument("--max-price", type=float, default=0.6, help="most dollars an hour; default 0.60")
    add("boxes", boxes, "List the machines this app has rented and not ended.")
    r = add("resume", resume, "Go on with a machine after this computer lost it, or after it stopped.")
    r.add_argument("id", type=int)
    r.add_argument("--max-cost", type=float, help="a new limit, counted from the first start")
    add("destroy", lambda args: known(args.id).destroy(), "End a rental and delete what is on it.").add_argument(
        "id", type=int
    )
    return p


def main():
    words = sys.argv[1:]
    split = words.index("--") if "--" in words else len(words)
    args = parser().parse_args(words[:split])
    args.options = words[split + 1 :]
    try:
        args.action(args)
    except (CloudError, media.MediaError) as error:
        sys.exit(f"Error: {error}")
