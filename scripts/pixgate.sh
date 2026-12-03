#!/bin/bash
# pixel-content gate: whole-clip luma stats via signalstats; PASS if YMAX-YMIN >= 12 on any frame
f="$1"
[ -f "$f" ] || { echo "MISSING $(basename $f)"; exit 2; }
sz=$(stat -c%s "$f")
# collect per-frame YMIN/YMAX across the whole clip, take global extremes
out=$(ffmpeg -hide_banner -nostats -i "$f" -vf signalstats,metadata=print -f null - 2>&1)
ymin=$(echo "$out" | grep -oiE "signalstats.YMIN=[0-9.]+" | grep -oE "[0-9.]+$" | sort -n | head -1)
ymax=$(echo "$out" | grep -oiE "signalstats.YMAX=[0-9.]+" | grep -oE "[0-9.]+$" | sort -n | tail -1)
yavgmax=$(echo "$out" | grep -oiE "signalstats.YAVG=[0-9.]+" | grep -oE "[0-9.]+$" | sort -n | tail -1)
[ -z "$ymin" ] && { echo "FILE=$(basename $f) size=${sz}B NOSTATS(corrupt?)"; exit 3; }
rng=$(awk "BEGIN{print $ymax-$ymin}")
verdict=BLACK_FAILED
awk "BEGIN{exit !($rng>=12)}" && verdict=REAL_PIXELS
echo "FILE=$(basename $f) size=${sz}B YMIN=$ymin YMAX=$ymax range=$rng YAVGmax=$yavgmax => $verdict"
