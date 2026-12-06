#!/bin/bash
# Rebuild NL-001 samples from samples/raw/ (ffmpeg from imageio-ffmpeg, no system ffmpeg needed)
set -euo pipefail
cd "$(dirname "$0")/.."
FF=${FF:-$(.venv/bin/python -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())")}
mkdir -p samples/A_single samples/B_match samples/C_occlusion samples/D_overhead_optional
enc() { "$FF" -hide_banner -loglevel error -y "$@"; }

# A: single player + ball, 640x480 native, 3s..9s
enc -ss 3 -t 6 -i samples/raw/scissors_soccer.ogv -an -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p \
  samples/A_single/A_single_640x480_2997fps.mp4
enc -i samples/A_single/A_single_640x480_2997fps.mp4 -r 10 -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p \
  samples/A_single/A_single_640x480_10fps.mp4
enc -i samples/A_single/A_single_640x480_2997fps.mp4 -frames:v 1 samples/A_single/A_single__first_frame.png

# B: broadcast, many players moving/passing, 720p, 5s..15s
enc -ss 5 -t 10 -i samples/raw/0bfacc_0.mp4 -an -vf scale=1280:720 -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p \
  samples/B_match/B_match_1280x720_25fps.mp4
enc -i samples/B_match/B_match_1280x720_25fps.mp4 -r 10 -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p \
  samples/B_match/B_match_1280x720_10fps.mp4
enc -i samples/B_match/B_match_1280x720_25fps.mp4 -frames:v 1 samples/B_match/B_match__first_frame.png

# C: crowded crossing/occlusion (green vs white), 720p, 6s..18s
enc -ss 6 -t 12 -i samples/raw/08fd33_0.mp4 -an -vf scale=1280:720 -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p \
  samples/C_occlusion/C_occlusion_1280x720_25fps.mp4
enc -i samples/C_occlusion/C_occlusion_1280x720_25fps.mp4 -r 10 -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p \
  samples/C_occlusion/C_occlusion_1280x720_10fps.mp4
enc -i samples/C_occlusion/C_occlusion_1280x720_25fps.mp4 -frames:v 1 samples/C_occlusion/C_occlusion__first_frame.png

# D (optional): overhead 4K -> 720p, 8s..20s
enc -ss 8 -t 12 -i samples/raw/amateur_torschuss.webm -an -vf scale=1280:720 -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p \
  samples/D_overhead_optional/D_overhead_1280x720_2997fps.mp4
enc -i samples/D_overhead_optional/D_overhead_1280x720_2997fps.mp4 -r 10 -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p \
  samples/D_overhead_optional/D_overhead_1280x720_10fps.mp4
enc -i samples/D_overhead_optional/D_overhead_1280x720_2997fps.mp4 -frames:v 1 samples/D_overhead_optional/D_overhead__first_frame.png
echo "samples rebuilt"
