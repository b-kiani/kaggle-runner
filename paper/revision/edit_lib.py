"""Helpers to revise the MDPI manuscript XML: paragraph replacement/insertion with
simple markup, highlighted new text, tables cloned from the template's style."""
import re, html

MATHFONT = '<w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/>'
HL_NEW = 'yellow'      # revised text
HL_TBD = 'cyan'        # pending numbers / author check


def esc(s):
    return html.escape(s, quote=False)


class Doc:
    def __init__(self, xml, mark=True):
        self.mark = mark
        b = xml.index('<w:body>') + len('<w:body>')
        e = xml.index('</w:body>')
        self.head, body, self.foot = xml[:b], xml[b:e], xml[e:]
        segs = list(re.finditer(r'(<w:p[ >].*?</w:p>|<w:tbl>.*?</w:tbl>)', body, flags=re.S))
        self.items = [m.group(0) for m in segs]
        self.tail = body[segs[-1].end():]

    # ---------- lookup
    @staticmethod
    def text(p):
        return ''.join(re.findall(r'<(?:w|m):t[^>]*>([^<]*)</(?:w|m):t>', p))

    def find(self, prefix, start=0, kind='p'):
        pre = html.escape(prefix, quote=False)
        for i in range(start, len(self.items)):
            it = self.items[i]
            if kind == 'p' and it.startswith('<w:tbl>'):
                continue
            if kind == 'tbl' and not it.startswith('<w:tbl>'):
                continue
            t = self.text(it)
            tw = ''.join(re.findall(r'<w:t[^>]*>([^<]*)</w:t>', it))
            if any(x.startswith(pre) or x.startswith(prefix) for x in (t, tw)):
                return i
        raise KeyError(prefix)

    def ppr_of(self, style):
        for it in self.items:
            if f'<w:pStyle w:val="{style}"/>' in it and not it.startswith('<w:tbl>'):
                m = re.search(r'<w:pPr>.*?</w:pPr>', it, flags=re.S)
                return m.group(0)
        return f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>'

    # ---------- runs from markup
    def _rpr(self, b=False, i=False, hl=None, sz=None, extra=''):
        s = ''
        if b: s += '<w:b/>'
        if i: s += '<w:i/>'
        s += extra
        if sz: s += f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
        if hl: s += f'<w:highlight w:val="{hl}"/>'
        return f'<w:rPr>{s}</w:rPr>' if s else ''

    def runs(self, markup, hl=None, sz=None, base_b=False, base_i=False, new=True):
        """markup: **bold**, *italic*, $math$, [[pending]]"""
        if hl is None:
            hl = HL_NEW if (self.mark and new) else None
        out = []
        tokens = re.split(r'(\$[^$]+\$|\[\[.*?\]\]|\*\*.+?\*\*|(?<![\w*])\*[^*\s][^*]*?\*(?![\w*]))', markup)
        for t in tokens:
            if not t:
                continue
            if t.startswith('$') and t.endswith('$'):
                out.append(self.math(t[1:-1], hl))
            elif t.startswith('[['):
                out.append(self.runs(t[2:-2], hl=HL_TBD, sz=sz, base_b=base_b, base_i=base_i))
            elif t.startswith('**'):
                out.append(self.runs(t[2:-2], hl=hl, sz=sz, base_b=True, base_i=base_i, new=new))
            elif t.startswith('*') and t.endswith('*') and len(t) > 2:
                out.append(self.runs(t[1:-1], hl=hl, sz=sz, base_b=base_b, base_i=True, new=new))
            else:
                out.append(f'<w:r>{self._rpr(base_b, base_i, hl, sz)}<w:t xml:space="preserve">{esc(t)}</w:t></w:r>')
        return ''.join(out)

    # ---------- OMML
    def _mr(self, s, hl, upright=False):
        sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if upright else ''
        h = f'<w:highlight w:val="{hl}"/>' if hl else ''
        return f'<m:r>{sty}<w:rPr>{MATHFONT}{h}</w:rPr><m:t xml:space="preserve">{esc(s)}</m:t></m:r>'

    def _atoms(self, s):
        i = 0; atoms = []
        while i < len(s):
            c = s[i]
            if c == '{':
                d = 1; j = i + 1
                while d:
                    if s[j] == '{': d += 1
                    elif s[j] == '}': d -= 1
                    j += 1
                atoms.append(('grp', s[i + 1:j - 1])); i = j
            elif c == '\\':
                m = re.match(r'\\([A-Za-z]+)', s[i:])
                atoms.append(('word', m.group(1))); i += len(m.group(0))
            elif c in '_^':
                atoms.append(('op', c)); i += 1
            else:
                atoms.append(('ch', c)); i += 1
        return atoms

    def _omml(self, s, hl):
        atoms = self._atoms(s)
        out = []; k = 0

        def render(a):
            kind, v = a
            if kind == 'grp':
                if re.fullmatch(r'[A-Za-z]{2,}', v):
                    return self._mr(v, hl, upright=True)
                return self._omml(v, hl)
            if kind == 'word':
                return self._mr(v, hl, upright=True)
            return self._mr(v, hl, upright=not v.isalpha())

        while k < len(atoms):
            a = atoms[k]
            if k + 2 < len(atoms) + 1 and k + 1 < len(atoms) and atoms[k + 1] == ('op', '_') and k + 2 < len(atoms):
                base, sub = render(a), render(atoms[k + 2])
                if k + 4 < len(atoms) + 0 and k + 3 < len(atoms) and atoms[k + 3] == ('op', '^'):
                    sup = render(atoms[k + 4])
                    out.append(f'<m:sSubSup><m:e>{base}</m:e><m:sub>{sub}</m:sub><m:sup>{sup}</m:sup></m:sSubSup>'); k += 5
                else:
                    out.append(f'<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>'); k += 3
            elif k + 1 < len(atoms) and atoms[k + 1] == ('op', '^') and k + 2 < len(atoms):
                out.append(f'<m:sSup><m:e>{render(a)}</m:e><m:sup>{render(atoms[k + 2])}</m:sup></m:sSup>'); k += 3
            else:
                # merge consecutive plain chars
                if a[0] == 'ch' and not a[1].isalpha():
                    j = k; buf = ''
                    while j < len(atoms) and atoms[j][0] == 'ch' and not atoms[j][1].isalpha() and not (j + 1 < len(atoms) and atoms[j + 1][0] == 'op'):
                        buf += atoms[j][1]; j += 1
                    if buf:
                        out.append(self._mr(buf, hl, upright=True)); k = j; continue
                out.append(render(a)); k += 1
        return ''.join(out)

    def math(self, s, hl):
        return f'<m:oMath>{self._omml(s, hl)}</m:oMath>'

    # ---------- paragraphs
    def para(self, style, markup, ppr=None, **kw):
        ppr = ppr or self.ppr_of(style)
        return f'<w:p>{ppr}{self.runs(markup, **kw)}</w:p>'

    def replace(self, prefix, markup, style=None, start=0, **kw):
        i = self.find(prefix, start)
        old = self.items[i]
        m = re.search(r'<w:pPr>.*?</w:pPr>', old, flags=re.S)
        ppr = m.group(0) if m and style is None else None
        self.items[i] = self.para(style or re.search(r'w:pStyle w:val="([^"]+)"', old).group(1), markup, ppr=ppr, **kw)
        return i

    def insert_after(self, prefix, elems, start=0, kind='p'):
        i = self.find(prefix, start, kind=kind) if isinstance(prefix, str) else prefix
        self.items[i + 1:i + 1] = elems
        return i + len(elems)

    def sub_in(self, prefix, old, new, start=0, kind='p', count=1):
        """plain-text substitution inside an element's w:t (old must sit in one run)."""
        i = self.find(prefix, start, kind=kind)
        it = self.items[i]
        o = esc(old)
        assert o in it, (prefix, old)
        hl = f'<w:highlight w:val="{HL_NEW}"/>' if self.mark else ''
        # split the run containing old
        def rep(m):
            run = m.group(0)
            if o not in run: return run
            rpr = re.search(r'<w:rPr>(.*?)</w:rPr>', run, flags=re.S)
            r0 = rpr.group(1) if rpr else ''
            rp = f'<w:rPr>{r0}</w:rPr>'
            rph = f'<w:rPr>{r0}{hl}</w:rPr>'
            return run.replace(o, f'</w:t></w:r><w:r>{rph}<w:t xml:space="preserve">{esc(new)}</w:t></w:r><w:r>{rp}<w:t xml:space="preserve">', 1)
        n = 0
        def rep_once(m):
            nonlocal n
            if n >= count or o not in m.group(0): return m.group(0)
            n += 1; return rep(m)
        self.items[i] = re.sub(r'<w:r>(?:(?!</w:r>).)*?</w:r>|<w:r [^>]*>(?:(?!</w:r>).)*?</w:r>', rep_once, it, flags=re.S)
        self.items[i] = re.sub(r'<w:t>', '<w:t xml:space="preserve">', self.items[i])
        assert n, (prefix, old)

    # ---------- tables
    def table(self, widths, rows, header_rows=1, bold_rows=(), sz=17, indent=None, center=False, left_cols=(0,)):
        W = sum(widths)
        jc = '<w:jc w:val="center"/>' if center else ''
        ind = f'<w:tblInd w:w="{indent}" w:type="dxa"/>' if indent is not None else ''
        tblpr = (f'<w:tblPr><w:tblW w:w="{W}" w:type="dxa"/>{jc}{ind}<w:tblBorders><w:top w:val="single" w:sz="8" w:space="0" w:color="auto"/>'
                 f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="auto"/></w:tblBorders><w:tblLayout w:type="fixed"/>'
                 f'<w:tblCellMar><w:left w:w="57" w:type="dxa"/><w:right w:w="57" w:type="dxa"/></w:tblCellMar>'
                 f'<w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="1" w:lastColumn="0" w:noHBand="0" w:noVBand="1"/></w:tblPr>')
        grid = '<w:tblGrid>' + ''.join(f'<w:gridCol w:w="{w}"/>' for w in widths) + '</w:tblGrid>'
        trs = []
        for r, row in enumerate(rows):
            hdr = r < header_rows
            last_hdr = r == header_rows - 1
            tcs = []
            ci = 0
            for c, cell in enumerate(row):
                span = 1
                if isinstance(cell, tuple):
                    cell, span = cell
                w = sum(widths[ci:ci + span])
                border = '<w:tcBorders><w:bottom w:val="single" w:sz="4" w:space="0" w:color="auto"/></w:tcBorders>' if last_hdr else ''
                gs = f'<w:gridSpan w:val="{span}"/>' if span > 1 else ''
                jcl = '<w:jc w:val="left"/>' if (ci in left_cols) else ''
                ppr = f'<w:pPr><w:pStyle w:val="MDPI42tablebody"/><w:spacing w:line="240" w:lineRule="auto"/>{jcl}</w:pPr>'
                cs = str(cell)
                for a, b_ in [('ε_k', '$ε_{k}$'), ('ε_miss', '$ε_{miss}$'), ('ε_rec', '$ε_{rec}$'), ('ε_min', '$ε_{min}$'), ('n_k', '$n_{k}$'),
                              ('n_B', '$n_{B}$'), ('π_A', '$π_{A}$'), ('R_miss|A', '$R_{miss|A}$')]:
                    if '$' not in cs: cs = cs.replace(a, b_)
                    elif a in cs and b_ not in cs: cs = cs.replace(a, b_)
                body = self.runs(cs, sz=sz, base_b=(hdr or r in bold_rows))
                tcs.append(f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{gs}{border}<w:vAlign w:val="center"/></w:tcPr><w:p>{ppr}{body}</w:p></w:tc>')
                ci += span
            trpr = '<w:trPr><w:tblHeader/></w:trPr>' if hdr else ''
            trs.append(f'<w:tr>{trpr}{"".join(tcs)}</w:tr>')
        return f'<w:tbl>{tblpr}{grid}{"".join(trs)}</w:tbl>'

    def caption(self, markup):
        return self.para('MDPI41tablecaption', markup)

    def footer(self, markup):
        return self.para('MDPI43tablefooter', markup)

    def xml(self):
        return self.head + ''.join(self.items) + self.tail + self.foot
