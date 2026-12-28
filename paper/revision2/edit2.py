"""Round-2 editing helpers: phrase-level edits with highlighting on top of the round-1 library."""
import re

import edit_lib_base as base
from edit_lib_base import Doc as _Doc, esc

TOK = re.compile(r'<w:r(?: [^>]*)?>.*?</w:r>|<m:oMathPara>.*?</m:oMathPara>|<m:oMath>.*?</m:oMath>|<w:hyperlink.*?</w:hyperlink>|<[^>]+>', re.S)


def strip_highlight(xml):
    return re.sub(r'<w:highlight w:val="\w+"/>', '', xml)


class Doc(_Doc):
    def __init__(self, xml, mark=True):
        super().__init__(strip_highlight(xml), mark)
        self.n_edits = 0

    # upright multi-letter subscripts, including "miss|A"
    def _omml(self, s, hl):
        return super()._omml(s, hl)

    def _atoms(self, s):
        return super()._atoms(s)

    def math(self, s, hl):
        s = s.replace('R_{miss|A}', 'R_{\x02}').replace('ε_{miss|A}', 'ε_{\x02}')
        x = f'<m:oMath>{self._omml(s, hl)}</m:oMath>'
        return x.replace('\x02', 'miss|A')

    def table_cells(self, i):
        return re.findall(r'<w:tr[ >].*?</w:tr>', self.items[i], flags=re.S)

    # ---------------------------------------------------------------- phrase edits
    @staticmethod
    def _split(p):
        """paragraph xml -> (prefix incl. pPr, [tokens], suffix)"""
        m = re.match(r'(<w:p(?: [^>]*)?>(?:<w:pPr>.*?</w:pPr>)?)(.*)(</w:p>)$', p, flags=re.S)
        return m.group(1), TOK.findall(m.group(2)), m.group(3)

    @staticmethod
    def _run_text(t):
        if not t.startswith(('<w:r>', '<w:r ')):
            return None
        if '<w:drawing' in t or '<w:fldChar' in t or '<w:tab/>' in t:
            return None
        return ''.join(re.findall(r'<w:t(?: [^>]*)?>([^<]*)</w:t>', t))

    def _edit_par(self, p, old, new, where=''):
        """replace `old` (plain text, no maths) by `new` (markup) inside one paragraph; runs are split as needed"""
        pre, toks, suf = self._split(p)
        texts, pos, s = [], [], ''
        for t in toks:
            r = self._run_text(t)
            pos.append(len(s))
            texts.append(r)
            s += r if r is not None else ('\x01' if t.startswith(('<m:', '<w:hyperlink', '<w:r')) else '')
        o = esc(old)
        assert s.count(o) == 1, (where, s.count(o), old)
        a, b = s.index(o), s.index(o) + len(o)
        out, done = [], False
        for t, r, q in zip(toks, texts, pos):
            if r is None or q + len(r) <= a or q >= b:
                if r is not None and q >= b and not done:
                    pass
                out.append(t)
                continue
            rpr = re.search(r'<w:rPr>(.*?)</w:rPr>', t, flags=re.S)
            r0 = rpr.group(1) if rpr else ''
            mk = lambda x: f'<w:r>{"<w:rPr>" + r0 + "</w:rPr>" if r0 else ""}<w:t xml:space="preserve">{x}</w:t></w:r>' if x else ''  # noqa: E731
            out.append(mk(r[:max(a - q, 0)]))
            if not done:
                if new:
                    x = self.runs(new, base_b='<w:b/>' in r0, base_i='<w:i/>' in r0)
                    sz = re.search(r'<w:sz w:val="(\d+)"/>', r0)
                    if sz:
                        x = self.runs(new, base_b='<w:b/>' in r0, base_i='<w:i/>' in r0, sz=int(sz.group(1)))
                    out.append(x)
                done = True
            out.append(mk(r[b - q:]) if q + len(r) > b else '')
        self.n_edits += 1
        return pre + ''.join(out) + suf

    def edit(self, prefix, *pairs, start=0):
        i = prefix if isinstance(prefix, int) else self.find(prefix, start)
        for old, new in pairs:
            self.items[i] = self._edit_par(self.items[i], old, new, where=str(prefix)[:40])
        return i

    def append(self, prefix, markup, start=0):
        """append highlighted text at the end of a paragraph"""
        i = prefix if isinstance(prefix, int) else self.find(prefix, start)
        self.items[i] = self.items[i][:-len('</w:p>')] + self.runs(' ' + markup) + '</w:p>'
        self.n_edits += 1
        return i

    def edit_cell(self, i, row_text, col, new, bold=None):
        """replace the content of one table cell (row located by the text of its first cells)"""
        rows = re.findall(r'<w:tr[ >].*?</w:tr>', self.items[i], flags=re.S)
        hit = [r for r in rows if row_text in _Doc.text(r)] if isinstance(row_text, str) else [rows[row_text]]
        assert len(hit) == 1, (row_text, len(hit))
        r = hit[0]
        cells = re.findall(r'<w:tc>.*?</w:tc>', r, flags=re.S)
        c = cells[col]
        ps = re.findall(r'<w:p[ >].*?</w:p>', c, flags=re.S)
        pre = re.match(r'(<w:p(?: [^>]*)?>(?:<w:pPr>.*?</w:pPr>)?)', ps[0], flags=re.S).group(1)
        r0 = re.search(r'<w:sz w:val="(\d+)"/>', ps[0])
        b = ('<w:b/>' in ps[0]) if bold is None else bold
        c2 = c.replace(''.join(ps) if ''.join(ps) in c else ps[0], pre + self.runs(new, sz=int(r0.group(1)) if r0 else 16, base_b=b) + '</w:p>', 1)
        cells2 = list(cells)
        cells2[col] = c2
        r2 = r.replace(''.join(cells), ''.join(cells2), 1)
        assert r2 != r
        self.items[i] = self.items[i].replace(r, r2, 1)
        self.n_edits += 1
