#!/bin/bash
source ~/finn/.venv/bin/activate; source ~/finn/env.sh
MAC=$(ip link show eth0 | grep -o "link/ether [0-9a-f:]*" | cut -d' ' -f2)
[ "$MAC" = "00:15:5d:51:8e:41" ] || { echo "wrong MAC: $MAC"; exit 1; }
for d in "$@"; do
  n=${d%%:*}; f=${d##*:}; tag=${n}_fps${f}; out=$HOME/thesis/build_full_z2/$tag
  [ -f $out/bitfile/finn-accel.bit ] && { echo "skip $tag"; continue; }
  python ~/thesis/src/fold_check.py $n $f || { echo "fold check failed: $tag"; continue; }
  ( time python ~/thesis/src/finn_build2.py $n $f </dev/null ) > ~/thesis/results/z2_$tag.log 2>&1
  if [ -f $out/bitfile/finn-accel.bit ]; then
    mkdir -p ~/thesis/artifacts/z2_$tag; cp -r $out/bitfile $out/driver $out/report ~/thesis/artifacts/z2_$tag/
    echo "done $tag"
  else echo "FAILED $tag (see results/z2_$tag.log)"; fi
done
