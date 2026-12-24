#!/bin/bash
# Runs on a rented machine, started by cloud.py: sets up both apps, waits for the videos, then
# makes each one 3D. It brings its own ffmpeg: Ubuntu 24.04's 6.1 adds a frame to the end of a
# video, and frames have to line up between the two passes.
#
# In this folder: videos.txt (names in in/), options.txt (for 3d_anything.py, one per line) and
# ready (all videos have arrived). It leaves results in out/, their hashes in results.txt, and
# its exit code in exit.
cd "$(dirname "$0")" || exit 1
HERE=$PWD
rm -f exit
trap 'echo "$?" > "$HERE/exit"' EXIT
export PATH="$HERE/ffmpeg/bin:$HOME/.local/bin:$PATH" DEBIAN_FRONTEND=noninteractive UPSCALE_ANYTHING="$HERE/upscale-anything"
BUILD=autobuild-2026-11-30-12-45/ffmpeg-n9.1-7-gb19b76de55-linux64-gpl-9.1.tar.xz  # month-end builds stay up
BUILD_SHA=1baa4ab43583a6c9882e7c7e61ed3bf16f8f09254c9a4265d616c30fe1fdf173

set -e
if [ ! -f set-up ]; then
  echo "Installing system packages"
  apt-get update -qq
  # The compiler and Python's headers are for Triton, which builds code for the GPU at the first run.
  apt-get install -y -qq git python3 python3-venv curl ca-certificates xz-utils \
    build-essential python3-dev > /dev/null 2>&1
  curl -fsSL --retry 3 -o ffmpeg.tar.xz "https://github.com/BtbN/FFmpeg-Builds/releases/download/$BUILD"
  echo "$BUILD_SHA  ffmpeg.tar.xz" | sha256sum -c --quiet
  mkdir -p ffmpeg && tar xJf ffmpeg.tar.xz -C ffmpeg --strip-components=1 && rm ffmpeg.tar.xz
  command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh > /dev/null 2>&1
  echo "Setting up both apps and their models"
  (cd upscale-anything && python3 scripts/setup.py --models) > setup-upscale.log 2>&1 &
  upscale=$!
  (cd 3d-anything && python3 scripts/setup.py --models) > setup-3d.log 2>&1 &
  threed=$!
  failed=
  wait "$upscale" || failed=setup-upscale.log
  wait "$threed" || failed="$failed setup-3d.log"
  for log in $failed; do
    echo "Setup failed ($log):"
    tail -n 30 "$log"
  done
  [ -z "$failed" ]
  grep -h "^GPU:\|^NVIDIA enlarger\|^View synthesis\|^Restore engine" setup-upscale.log setup-3d.log
  if ffmpeg -v quiet -f lavfi -i color=size=320x180:duration=0.2 -pix_fmt p010le -c:v hevc_nvenc -f null -; then
    echo "Video encoder: the GPU's"
  else
    echo "Video encoder: the processor"
  fi
  # This machine has its own drivers and cores: find out now, not after an hour of work.
  for app in upscale-anything 3d-anything; do
    (cd $app && .venv/bin/python -m unittest discover -s tests) > tests.log 2>&1 || {
      echo "The tests of $app fail on this machine:"
      tail -n 40 tests.log
      exit 1
    }
  done
  echo "Trying everything on a one-second clip"
  ffmpeg -v error -y -f lavfi -i testsrc2=size=640x480:rate=30000/1001:duration=1 -f lavfi -i sine=duration=1 \
    -c:v libx264 -pix_fmt yuv420p -c:a aac trial.mkv
  mkdir -p trial
  THREED_OUTPUT=$HERE/trial 3d-anything/.venv/bin/python 3d-anything/scripts/3d_anything.py trial.mkv --upscale > trial.log 2>&1 || {
    echo "The trial failed:"
    grep -m 5 "error:" trial.log
    tail -n 40 trial.log
    exit 1
  }
  rm -r trial
  touch set-up
fi

until [ -f ready ]; do sleep 2; done
echo "Setup done after $((SECONDS / 60)) minutes"
set +e

mkdir -p out
export THREED_OUTPUT="$HERE/out"
mapfile -t options < options.txt
failed=0
while IFS= read -r name; do
  began=$SECONDS
  echo "Video: $name"
  # Its own stdin, or it would eat the list of videos.
  if 3d-anything/.venv/bin/python -u 3d-anything/scripts/3d_anything.py "in/$name" "${options[@]}" 2>&1 < /dev/null; then
    echo "Took $(((SECONDS - began) / 60)) minutes"
  else
    failed=1
  fi
  (cd out && find . -maxdepth 1 -name '*.mp4' -printf '%P\0' | sort -z | xargs -0 -r sha256sum) > results.tmp
  mv results.tmp results.txt
done < videos.txt
exit "$failed"
