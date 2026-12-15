#!/bin/bash
# Verify MD5 of VTUAD container zips in the Windows Downloads folder and copy matching ones into data/external/vtuad.
cd "$(dirname "$0")/../data/external/vtuad"
D=${1:-/mnt/c/Users/ASUS/Downloads}
while IFS=$'\t' read -r f sum url; do
  want=${sum#md5:}
  if [ -f "$f" ] && [ "$(md5sum "$f" | cut -d' ' -f1)" = "$want" ]; then echo "have   $f"; continue; fi
  if [ -f "$D/$f" ]; then
    if [ "$(md5sum "$D/$f" | cut -d' ' -f1)" = "$want" ]; then rm -f "$f"; cp "$D/$f" . && echo "IMPORT $f"; else echo "BADMD5 $f (still downloading?)"; fi
  else echo "absent $f"; fi
done < containers_manifest.tsv
