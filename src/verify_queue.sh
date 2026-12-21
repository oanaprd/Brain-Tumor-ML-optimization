#!/bin/bash
source ~/finn/.venv/bin/activate; source ~/finn/env.sh
MAC=$(ip link show eth0 | grep -o "link/ether [0-9a-f:]*" | cut -d' ' -f2)
[ "$MAC" = "00:15:5d:51:8e:41" ] || { echo "wrong MAC: $MAC"; exit 1; }
for d in "$@"; do
  n=${d%%:*}; f=${d##*:}; tag=${n}_fps${f}
  [ -f ~/thesis/folds/$tag.json ] || { echo "no folding file for $tag"; continue; }
  python ~/thesis/src/make_verify.py $n 10 || { echo "make_verify failed: $tag"; continue; }
  ( time timeout 3h python ~/thesis/src/finn_build2.py $n $f 10 </dev/null ) > ~/thesis/results/verify_$tag.log 2>&1
  echo "$tag: $(grep -h 'Verification for' ~/thesis/build_full_z2/${tag}_ver/build_dataflow.log 2>/dev/null | tail -1)"
done
