"""Renumber citations by order of first appearance and reorder the reference list."""
import re, sys
sys.path.insert(0, '/home/claude/scripts')
from edit_lib import Doc

src, out = sys.argv[1], sys.argv[2]
d = Doc(open(src, encoding='utf-8').read())
ref_head = d.find('References')
refs = [i for i in range(ref_head + 1, len(d.items)) if 'MDPI81references' in d.items[i]]
nref = len(refs)
CIT = re.compile(r'\[(\d+(?:\s*[–,\-]\s*\d+)*)\]')

def expand(s):
    out = []
    for part in s.split(','):
        part = part.strip()
        m = re.match(r'(\d+)\s*[–\-]\s*(\d+)$', part)
        if m:
            out += list(range(int(m.group(1)), int(m.group(2)) + 1))
        else:
            out.append(int(part))
    return out

def compress(nums):
    nums = sorted(set(nums)); out = []; i = 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1: j += 1
        if j - i >= 2: out.append(f'{nums[i]}–{nums[j]}')
        elif j == i + 1: out += [str(nums[i]), str(nums[j])]
        else: out.append(str(nums[i]))
        i = j + 1
    return ','.join(out)

order = []
body_items = d.items[:ref_head]
for it in body_items:
    for t in re.findall(r'<w:t[^>]*>([^<]*)</w:t>', it):
        for m in CIT.finditer(t):
            for n in expand(m.group(1)):
                if 1 <= n <= nref and n not in order:
                    order.append(n)
missing = [n for n in range(1, nref + 1) if n not in order]
print('uncited refs:', missing)
order += missing
mapping = {old: new + 1 for new, old in enumerate(order)}

def fix_t(m):
    t = m.group(2)
    t = CIT.sub(lambda c: '[' + compress([mapping.get(n, n) for n in expand(c.group(1))]) + ']'
                if all(1 <= n <= nref for n in expand(c.group(1))) else c.group(0), t)
    return m.group(1) + t + m.group(3)

for k in range(ref_head):
    d.items[k] = re.sub(r'(<w:t[^>]*>)([^<]*)(</w:t>)', fix_t, d.items[k])
old_refs = [d.items[i] for i in refs]
for pos, old in zip(refs, order):
    d.items[pos] = old_refs[old - 1]
open(out, 'w', encoding='utf-8').write(d.xml())
print('changed', sum(1 for o, n in mapping.items() if o != n), 'numbers')
