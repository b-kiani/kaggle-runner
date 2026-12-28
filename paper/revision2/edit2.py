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

    # ---------------------------------------------------------------- tables whose cells mix old and new text
    def mixed(self, cell, sz, b=False):
        """cell markup: <<new>> segments are highlighted, everything else is unchanged text"""
        out = []
        for k, t in enumerate(re.split(r'<<(.*?)>>', cell, flags=re.S)):
            if t:
                out.append(self.runs(t, sz=sz, base_b=b, new=bool(k % 2)))
        return ''.join(out)

    def table2(self, widths, rows, header_rows=1, sz=16, small=14, left_cols=(0,), bold=(), borders_after=(), center=True):
        """rows of strings or (string, span); a newline starts a new line in the cell; a line starting with ~ is set small;
        a cell starting with _u_ is underlined; <<...>> marks new text"""
        W = sum(widths)
        head = (f'<w:tblPr><w:tblW w:w="{W}" w:type="dxa"/>{"<w:jc w:val=%scenter%s/>" % (chr(34), chr(34)) if center else ""}<w:tblBorders>'
                '<w:top w:val="single" w:sz="8" w:space="0" w:color="auto"/><w:bottom w:val="single" w:sz="8" w:space="0" w:color="auto"/></w:tblBorders>'
                '<w:tblLayout w:type="fixed"/><w:tblCellMar><w:top w:w="15" w:type="dxa"/><w:left w:w="57" w:type="dxa"/><w:bottom w:w="15" w:type="dxa"/><w:right w:w="57" w:type="dxa"/></w:tblCellMar>'
                '<w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="1" w:lastColumn="0" w:noHBand="0" w:noVBand="1"/></w:tblPr>')
        grid = '<w:tblGrid>' + ''.join(f'<w:gridCol w:w="{w}"/>' for w in widths) + '</w:tblGrid>'
        trs = []
        for r, row in enumerate(rows):
            tcs, ci = [], 0
            assert sum(c[1] if isinstance(c, tuple) else 1 for c in row) == len(widths), (r, row)
            for cell in row:
                span = 1
                if isinstance(cell, tuple):
                    cell, span = cell
                w = sum(widths[ci:ci + span])
                line = r == header_rows - 1 or r in borders_after or (r < header_rows - 1 and span > 1 and cell)
                bd = '<w:tcBorders><w:bottom w:val="single" w:sz="4" w:space="0" w:color="auto"/></w:tcBorders>' if line else ''
                gs = f'<w:gridSpan w:val="{span}"/>' if span > 1 else ''
                jc = '<w:jc w:val="left"/>' if ci in left_cols else ''
                ps = []
                u = cell.startswith('_u_')
                cell = cell[3:] if u else cell
                for ln in cell.split('\n'):
                    z = small if ln.startswith('~') else sz
                    body = self.mixed(ln.lstrip('~'), z, b=(r < header_rows or r in bold))
                    if u:
                        body = body.replace('</w:rPr><w:t', '<w:u w:val="single"/></w:rPr><w:t')
                        body = re.sub(r'(<w:highlight w:val="\w+"/>)(<w:u w:val="single"/>)', r'\1\2', body)
                    ps.append(f'<w:p><w:pPr><w:pStyle w:val="MDPI42tablebody"/><w:spacing w:line="240" w:lineRule="auto"/>{jc}</w:pPr>{body}</w:p>')
                tcs.append(f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{gs}{bd}<w:vAlign w:val="center"/></w:tcPr>{"".join(ps)}</w:tc>')
                ci += span
            tp = '<w:trPr><w:cantSplit/>' + ('<w:tblHeader/>' if r < header_rows else '') + '</w:trPr>'
            trs.append(f'<w:tr>{tp}{"".join(tcs)}</w:tr>')
        return f'<w:tbl>{head}{grid}{"".join(trs)}</w:tbl>'

    def mpara(self, style, markup):
        """paragraph mixing old and <<new>> text"""
        out = ''.join(self.runs(t, new=bool(k % 2)) for k, t in enumerate(re.split(r'<<(.*?)>>', markup, flags=re.S)) if t)
        return f'<w:p>{self.ppr_of(style)}{out}</w:p>'

    def cells(self, i):
        """plain text of a table as a list of rows"""
        return [[_Doc.text(c) for c in re.findall(r'<w:tc>.*?</w:tc>', r, flags=re.S)] for r in re.findall(r'<w:tr[ >].*?</w:tr>', self.items[i], flags=re.S)]

    def retail(self, prefix, phrase, markup, start=0):
        """keep a paragraph up to `phrase`, drop the rest and append `markup` (new)"""
        i = prefix if isinstance(prefix, int) else self.find(prefix, start)
        pre, toks, suf = self._split(self.items[i])
        o, out, s, texts = esc(phrase), [], '', []
        for t in toks:
            r = self._run_text(t)
            texts.append((t, r, len(s)))
            s += r if r is not None else ('\x01' if t.startswith(('<m:', '<w:hyperlink', '<w:r')) else '')
        assert s.count(o) == 1, (i, s.count(o), phrase)
        a = s.index(o)
        for t, r, q in texts:
            if r is None:
                if q < a:
                    out.append(t)
            elif q + len(r) <= a:
                out.append(t)
            elif q < a:
                rpr = re.search(r'<w:rPr>.*?</w:rPr>', t, flags=re.S)
                out.append(f'<w:r>{rpr.group(0) if rpr else ""}<w:t xml:space="preserve">{r[:a - q]}</w:t></w:r>')
        self.items[i] = pre + ''.join(out) + self.runs(markup) + suf
        self.n_edits += 1
        return i
