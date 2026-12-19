set -e
cd /home/claude/work
for v in marked clean; do
python3 /home/claude/scripts/fill_tokens.py >/dev/null; python3 /home/claude/scripts/revise_filled.py $v doc_$v.xml >/dev/null
python3 /home/claude/scripts/renumber.py doc_$v.xml doc_${v}2.xml >/dev/null
rm -rf pk && cp -r un pk && cp doc_${v}2.xml pk/word/document.xml
(cd pk && rm -f ../$v.docx && zip -qXrDy ../$v.docx .)
python3 /mnt/skills/public/docx/scripts/office/validate.py $v.docx --original orig.docx 2>&1 | tail -3
done
