import json, re, sys, os
src = open('/home/claude/scripts/revise.py').read()
vals = json.load(open('/home/claude/scripts/c23.json')) if os.path.exists('/home/claude/scripts/c23.json') else {}
def sub(m):
    k = m.group(0)
    return vals.get(k, '[[–]]')
out = re.sub(r'C23_[a-z0-9_]+', sub, src)
open('/home/claude/scripts/revise_filled.py', 'w').write(out)
print('unfilled:', sorted(set(re.findall(r'C23_[a-z0-9_]+', src)) - set(vals)))
