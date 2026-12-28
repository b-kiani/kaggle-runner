#!/usr/bin/env bash
# build.sh marked|clean OUT.docx : apply the round-2 edits to the reviewed manuscript and pack a docx
set -e
HERE=$(cd "$(dirname "$0")" && pwd); W=$(mktemp -d)
cp -r "${MS_UN:-/home/claude/rev/un}" "$W/un"
python3 "$HERE/revise2.py" "$1" "$W/un/word/document.xml"
python3 - "$W/un" <<'P'
import re, sys, glob
for f in glob.glob(sys.argv[1] + '/docProps/*.xml') + glob.glob(sys.argv[1] + '/word/header*.xml') + glob.glob(sys.argv[1] + '/word/footer*.xml'):
    s = open(f, encoding='utf-8').read()
    t = s.replace('Per-Class Recall Guarantees', 'Per-Class Recall Budgets')
    if t != s: open(f, 'w', encoding='utf-8').write(t); print('title updated in', f.split('/')[-1])
P
cp "$HERE/fig1.png" "$W/un/word/media/image1.png"
cd "$W/un"; rm -f "$2"; zip -q -X "$2" '[Content_Types].xml'; zip -q -X -D -r "$2" . -x '[Content_Types].xml'
rm -rf "$W"
