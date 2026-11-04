"""Build the manuscript as a .docx from the official MDPI IoT Word template.

The template is unpacked, its sample body is replaced by generated paragraphs that use the template's own
MDPI styles (MDPI_2.1_heading1, MDPI_3.1_text, MDPI_4.1_table_caption, ...), and the package is zipped
again. Inline markup understood by `runs()`:
    **bold**  *italic*  ^{superscript}  _{subscript}  $latex$ (inline equation)  [@key] / [@k1;@k2] (citation)
Citations are numbered in order of first appearance; ranges are compressed ([1–3]).
"""
from __future__ import annotations

import os
import re
import shutil
import struct
import tempfile
import zipfile
from xml.sax.saxutils import escape

TEXT_W = 7857        # dxa, text column (indented by 2608)
FULL_W = 10467       # dxa, full page width inside margins
INDENT = 2608
EMU_PER_DXA = 635    # 1 dxa = 1/1440 in = 635 EMU


def _png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    w, h = struct.unpack(">II", head[16:24])
    return w, h


def latex_omml(latex, display=False):
    import latex2mathml.converter as L
    import mathml2omml
    mml = L.convert(latex, display="block" if display else "inline")
    om = mathml2omml.convert(mml)
    # unwrap <m:box><m:e>...</m:e></m:box> grouping (purely structural; some renderers drop boxed content)
    prev = None
    while prev != om:
        prev = om
        om = re.sub(r"<m:box>(?:<m:boxPr>.*?</m:boxPr>)?<m:e>((?:(?!<m:box>).)*?)</m:e></m:box>", r"\1", om, flags=re.S)
    # merge consecutive upright single-letter runs (\mathrm{miss}) into one run
    run = r'<m:r><m:rPr><m:sty m:val="p"/></m:rPr><m:t>([A-Za-z]+)</m:t></m:r>'
    prev = None
    while prev != om:
        prev = om
        om = re.sub(run + run, r'<m:r><m:rPr><m:sty m:val="p"/></m:rPr><m:t>\1\2</m:t></m:r>', om)
    return om


class Manuscript:
    def __init__(self, template, refs):
        self.tmp = tempfile.mkdtemp(prefix="mdpi_")
        with zipfile.ZipFile(template) as z:
            z.extractall(self.tmp)
        self.doc_path = os.path.join(self.tmp, "word", "document.xml")
        self.xml = open(self.doc_path, encoding="utf8").read()
        self.body = []
        self.refs = refs                # key -> formatted reference (markup allowed)
        self.cite_order = []
        self.images = []
        self.fig_n = 0
        self.tab_n = 0
        self.eq_n = 0
        self.alg_n = 0
        self.labels = {}

    # ------------------------------------------------------------------ inline markup
    def _cite(self, keys):
        nums = []
        for k in keys:
            k = k.strip().lstrip("@")
            if k not in self.refs:
                raise KeyError(f"unknown reference {k}")
            if k not in self.cite_order:
                self.cite_order.append(k)
            nums.append(self.cite_order.index(k) + 1)
        nums = sorted(set(nums))
        parts, i = [], 0
        while i < len(nums):
            j = i
            while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
                j += 1
            if j - i >= 2:
                parts.append(f"{nums[i]}–{nums[j]}")
            else:
                parts.extend(str(n) for n in nums[i:j + 1])
            i = j + 1
        return "[" + ",".join(parts) + "]"

    def runs(self, text, base_rpr=""):
        """Markup -> sequence of <w:r> / <m:oMath> XML."""
        out = []
        token = re.compile(r"(\*\*.+?\*\*|__[^_].*?__|\*[^*\s][^*]*?\*|\^\{.+?\}|_\{.+?\}|\$.+?\$|\[@[^\]]+\]|\{ref:[^}]+\})")
        for part in token.split(text):
            if not part:
                continue
            if part.startswith("**") and part.endswith("**") and len(part) > 4:
                out.append(self.runs(part[2:-2], base_rpr + "<w:b/>"))
            elif part.startswith("__") and part.endswith("__") and len(part) > 4:
                out.append(self.runs(part[2:-2], base_rpr + '<w:u w:val="single"/>'))
            elif part.startswith("*") and part.endswith("*") and len(part) > 2:
                out.append(self.runs(part[1:-1], base_rpr + "<w:i/>"))
            elif part.startswith("^{"):
                out.append(self._r(part[2:-1], base_rpr + '<w:vertAlign w:val="superscript"/>'))
            elif part.startswith("_{"):
                out.append(self._r(part[2:-1], base_rpr + '<w:vertAlign w:val="subscript"/>'))
            elif part.startswith("$") and part.endswith("$"):
                out.append(latex_omml(part[1:-1]))
            elif part.startswith("[@"):
                out.append(self._r(self._cite(part[1:-1].split(";")), base_rpr))
            elif part.startswith("{ref:"):
                out.append(self._r(self.labels.get(part[5:-1], "??" + part[5:-1]), base_rpr))
            else:
                out.append(self._r(part, base_rpr))
        return "".join(out)

    @staticmethod
    def _r(text, rpr=""):
        rp = f"<w:rPr>{rpr}</w:rPr>" if rpr else ""
        return f'<w:r>{rp}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'

    # ------------------------------------------------------------------ block elements
    def p(self, text, style="MDPI31text", ppr_extra="", rpr=""):
        self.body.append(f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{ppr_extra}</w:pPr>{self.runs(text, rpr)}</w:p>')

    def h1(self, text):
        self.p(text, "MDPI21heading1")

    def h2(self, text):
        self.p(text, "MDPI22heading2")

    def h3(self, text):
        self.p(text, "MDPI23heading3")

    def bullets(self, items, numbered=False):
        st = "MDPI37itemize" if numbered else "MDPI38bullet"
        for i, it in enumerate(items):
            sp = '<w:spacing w:before="60"/>' if i == 0 else ('<w:spacing w:after="60"/>' if i == len(items) - 1 else "")
            self.p(it, st, sp)

    def equation(self, latex, label=None):
        self.eq_n += 1
        if label:
            self.labels[label] = str(self.eq_n)
        om = latex_omml(latex, display=True)
        if not om.startswith("<m:oMathPara"):
            om = f"<m:oMathPara>{om}</m:oMathPara>"
        w1, w2 = TEXT_W - 431, 431
        self.body.append(
            f'<w:tbl><w:tblPr><w:tblW w:w="{TEXT_W}" w:type="dxa"/><w:tblInd w:w="{INDENT}" w:type="dxa"/>'
            '<w:tblCellMar><w:left w:w="0" w:type="dxa"/><w:right w:w="0" w:type="dxa"/></w:tblCellMar>'
            '<w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="1" w:lastColumn="0" w:noHBand="0" w:noVBand="1"/>'
            f'</w:tblPr><w:tblGrid><w:gridCol w:w="{w1}"/><w:gridCol w:w="{w2}"/></w:tblGrid><w:tr>'
            f'<w:tc><w:tcPr><w:tcW w:w="{w1}" w:type="dxa"/></w:tcPr><w:p><w:pPr><w:pStyle w:val="MDPI39equation"/></w:pPr>{om}</w:p></w:tc>'
            f'<w:tc><w:tcPr><w:tcW w:w="{w2}" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr><w:p><w:pPr><w:pStyle w:val="MDPI3aequationnumber"/></w:pPr>'
            f'{self._r(f"({self.eq_n})")}</w:p></w:tc></w:tr></w:tbl>')

    def theorem(self, head, text):
        self.body.append(f'<w:p><w:pPr><w:pStyle w:val="MDPI82theorem"/><w:spacing w:before="240" w:after="240"/></w:pPr>'
                         f'{self._r(head + " ", "<w:b/><w:i w:val=\"0\"/>")}{self.runs(text)}</w:p>')

    def proof(self, head, text):
        self.body.append(f'<w:p><w:pPr><w:pStyle w:val="MDPI83proof"/><w:spacing w:before="240" w:after="240"/></w:pPr>'
                         f'{self._r(head + " ", "<w:b/>")}{self.runs(text)}</w:p>')

    def figure(self, png, caption, label=None, width_cm=None, full=True):
        self.fig_n += 1
        if label:
            self.labels[label] = str(self.fig_n)
        n = len(self.images) + 1
        rid = f"rIdImg{n}"
        name = f"fig{n}.png"
        shutil.copy(png, os.path.join(self.tmp, "word", "media", name))
        self.images.append((rid, name))
        pw, ph = _png_size(png)
        max_w = (FULL_W if full else TEXT_W) * EMU_PER_DXA
        cx = int(min(max_w, (width_cm or 99) * 360000))
        cy = int(cx * ph / pw)
        ind = "" if full else f'<w:ind w:left="{INDENT}"/>'
        jc = '<w:jc w:val="center"/>' if full else '<w:jc w:val="left"/>'
        did = 1000 + n
        drawing = (f'<w:r><w:rPr><w:noProof/></w:rPr><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
                   f'<wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent l="0" t="0" r="0" b="0"/>'
                   f'<wp:docPr id="{did}" name="Figure {self.fig_n}"/><wp:cNvGraphicFramePr>'
                   '<a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/>'
                   '</wp:cNvGraphicFramePr><a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                   '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
                   '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
                   f'<pic:nvPicPr><pic:cNvPr id="{did}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr>'
                   f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
                   f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
                   '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>'
                   '</wp:inline></w:drawing></w:r>')
        self.body.append(f'<w:p><w:pPr><w:pStyle w:val="MDPI52figure"/>{ind}{jc}<w:keepNext/></w:pPr>{drawing}</w:p>')
        cap_ind = "" if full else ""
        self.body.append(f'<w:p><w:pPr><w:pStyle w:val="MDPI51figurecaption"/>{cap_ind}</w:pPr>'
                         f'{self._r(f"Figure {self.fig_n}. ", "<w:b/>")}{self.runs(caption)}</w:p>')

    def table(self, caption, header, rows, col_w, footer=None, label=None, full=False, header_rows=1,
              align=None, merges=None, bold_cells=None, font_pt=None):
        """header: list of header rows (each a list of cell markup); rows: body rows; col_w: dxa widths;
        merges: {(r, c): span} horizontal merges in the header (r relative to the header rows)."""
        self.tab_n += 1
        if label:
            self.labels[label] = str(self.tab_n)
        W = sum(col_w)
        self.body.append(f'<w:p><w:pPr><w:pStyle w:val="MDPI41tablecaption"/>{"<w:ind w:left=\"0\"/>" if full else ""}</w:pPr>'
                         f'{self._r(f"Table {self.tab_n}. ", "<w:b/>")}{self.runs(caption)}</w:p>')
        tblpr = (f'<w:tblPr><w:tblW w:w="{W}" w:type="dxa"/>'
                 + ('<w:jc w:val="center"/>' if full else f'<w:tblInd w:w="{INDENT}" w:type="dxa"/>')
                 + '<w:tblBorders><w:top w:val="single" w:sz="8" w:space="0" w:color="auto"/>'
                 '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="auto"/></w:tblBorders><w:tblLayout w:type="fixed"/>'
                 '<w:tblCellMar><w:left w:w="57" w:type="dxa"/><w:right w:w="57" w:type="dxa"/></w:tblCellMar>'
                 '<w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="1" w:lastColumn="0" w:noHBand="0" w:noVBand="1"/></w:tblPr>')
        grid = "<w:tblGrid>" + "".join(f'<w:gridCol w:w="{w}"/>' for w in col_w) + "</w:tblGrid>"
        sz = f'<w:sz w:val="{int(font_pt * 2)}"/><w:szCs w:val="{int(font_pt * 2)}"/>' if font_pt else ""
        trs = []
        all_rows = [(r, True) for r in header] + [(r, False) for r in rows]
        merges = merges or {}
        for ri, (row, is_head) in enumerate(all_rows):
            cells, ci, c = [], 0, 0
            while c < len(row):
                span = merges.get((ri, c), 1) if is_head else 1
                w = sum(col_w[ci:ci + span])
                last_head = is_head and ri == len(header) - 1
                borders = '<w:tcBorders><w:bottom w:val="single" w:sz="4" w:space="0" w:color="auto"/></w:tcBorders>' if (
                    last_head or (is_head and span > 1)) else ""
                gs = f'<w:gridSpan w:val="{span}"/>' if span > 1 else ""
                a = (align[ci] if align else ("left" if ci == 0 else "center"))
                bold = "<w:b/>" if is_head or (bold_cells and (ri - len(header), c) in bold_cells) else ""
                text = row[c]
                cells.append(f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{gs}{borders}<w:vAlign w:val="center"/></w:tcPr>'
                             f'<w:p><w:pPr><w:pStyle w:val="MDPI42tablebody"/><w:spacing w:line="240" w:lineRule="auto"/>'
                             f'<w:jc w:val="{a}"/></w:pPr>{self.runs(text, bold + sz)}</w:p></w:tc>')
                ci += span
                c += 1
            trh = "<w:trPr><w:tblHeader/></w:trPr>" if is_head else ""
            trs.append(f"<w:tr>{trh}{''.join(cells)}</w:tr>")
        self.body.append(f"<w:tbl>{tblpr}{grid}{''.join(trs)}</w:tbl>")
        if footer:
            self.body.append(f'<w:p><w:pPr><w:pStyle w:val="MDPI43tablefooter"/>{"<w:ind w:left=\"0\"/>" if full else ""}</w:pPr>{self.runs(footer)}</w:p>')

    def algorithm(self, title, lines, label=None):
        """Algorithm box: a one-column table with top/bottom rules; lines are (indent_level, markup)."""
        self.alg_n += 1
        if label:
            self.labels[label] = str(self.alg_n)
        W = TEXT_W
        rows = [f'<w:tr><w:tc><w:tcPr><w:tcW w:w="{W}" w:type="dxa"/><w:tcBorders><w:bottom w:val="single" w:sz="4" w:space="0" w:color="auto"/></w:tcBorders></w:tcPr>'
                f'<w:p><w:pPr><w:pStyle w:val="MDPI42tablebody"/><w:jc w:val="left"/></w:pPr>'
                f'{self._r(f"Algorithm {self.alg_n}. ", "<w:b/>")}{self.runs(title)}</w:p></w:tc></w:tr>']
        k = 0
        for i, (lvl, txt) in enumerate(lines):
            numbered = bool(txt) and not txt.startswith("**Input") and not txt.startswith("**Output")
            k += numbered
            num = f"{k}:" if numbered else ""
            lab = self._r(f"{num} ", '<w:sz w:val="16"/><w:szCs w:val="16"/>') if num else ""
            rows.append(f'<w:tr><w:tc><w:tcPr><w:tcW w:w="{W}" w:type="dxa"/></w:tcPr><w:p><w:pPr><w:pStyle w:val="MDPI42tablebody"/>'
                        f'<w:spacing w:line="240" w:lineRule="auto"/><w:jc w:val="left"/><w:ind w:left="{120 + 300 * lvl}"/></w:pPr>'
                        f'{lab}{self.runs(txt)}</w:p></w:tc></w:tr>')
        self.body.append(
            f'<w:tbl><w:tblPr><w:tblW w:w="{W}" w:type="dxa"/><w:tblInd w:w="{INDENT}" w:type="dxa"/>'
            '<w:tblBorders><w:top w:val="single" w:sz="8" w:space="0" w:color="auto"/><w:bottom w:val="single" w:sz="8" w:space="0" w:color="auto"/></w:tblBorders>'
            '<w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="57" w:type="dxa"/><w:right w:w="57" w:type="dxa"/></w:tblCellMar></w:tblPr>'
            f'<w:tblGrid><w:gridCol w:w="{W}"/></w:tblGrid>{"".join(rows)}</w:tbl>')
        self.p("", "MDPI31text")

    def back(self, label, text, first=False):
        sp = '<w:spacing w:before="240"/>' if first else ""
        self.body.append(f'<w:p><w:pPr><w:pStyle w:val="MDPI62backmatter"/>{sp}</w:pPr>{self._r(label + " ", "<w:b/>")}{self.runs(text)}</w:p>')

    def references(self):
        self.h1("References")
        for k in self.cite_order:
            self.body.append('<w:p><w:pPr><w:pStyle w:val="MDPI81references"/><w:numPr><w:ilvl w:val="0"/><w:numId w:val="3"/></w:numPr>'
                             f'<w:ind w:left="425" w:hanging="425"/></w:pPr>{self.runs(self.refs[k])}</w:p>')

    # ------------------------------------------------------------------ front matter
    def front(self, article_type, title, authors_xml_runs, affiliations, abstract, keywords):
        x = self.xml
        x = x.replace(">Type of the Paper (Article, Review, Communication, etc.)<", f">{escape(article_type)}<", 1)
        i = x.index('<w:pStyle w:val="MDPI12title"/>')
        a = x.index("<w:r", i)
        b = x.index("</w:p>", i)
        x = x[:a] + self.runs(title) + x[b:]
        if authors_xml_runs is not None:
            i = x.index('<w:pStyle w:val="MDPI13authornames"/>')
            a = x.index("<w:r", i)
            b = x.index("</w:p>", i)
            x = x[:a] + authors_xml_runs + x[b:]
        if affiliations is not None:
            # replace the three sample affiliation paragraphs
            first = x.index('<w:pStyle w:val="MDPI16affiliation"/>')
            start = x.rfind("<w:p ", 0, first)
            last = x.index("Correspondence:")
            end = x.index("</w:p>", last) + len("</w:p>")
            paras = "".join(f'<w:p><w:pPr><w:pStyle w:val="MDPI16affiliation"/></w:pPr>'
                            f'{a_ if a_.startswith("<w:r") else self.runs(a_)}</w:p>' for a_ in affiliations)
            x = x[:start] + paras + x[end:]
        # abstract
        i = x.index("A single paragraph of about 200 words maximum")
        pstart = x.rfind("<w:p ", 0, i)
        pend = x.index("</w:p>", i) + len("</w:p>")
        x = x[:pstart] + ('<w:p><w:pPr><w:pStyle w:val="MDPI17abstract"/><w:spacing w:before="0" w:after="0"/></w:pPr>'
                          f'{self.runs(abstract)}</w:p>') + x[pend:]
        i = x.index('<w:pStyle w:val="MDPI18keywords"/>')
        pstart = x.rfind("<w:p ", 0, i)
        pend = x.index("</w:p>", i) + len("</w:p>")
        x = x[:pstart] + ('<w:p><w:pPr><w:pStyle w:val="MDPI18keywords"/></w:pPr>'
                          f'{self._r("Keywords: ", "<w:b/>")}{self.runs("; ".join(keywords))}</w:p>') + x[pend:]
        self.xml = x

    # ------------------------------------------------------------------ save
    def save(self, out_docx, disclaimer=True):
        x = self.xml
        start = x.index("0. How to Use This Template")
        start = x.rfind("<w:p ", 0, start)
        # keep the publisher's note paragraph and sectPr
        note = x.index("Disclaimer/Publisher")
        note_start = x.rfind("<w:p ", 0, note)
        sect = x.rindex("<w:sectPr")
        tail = (x[note_start:sect] if disclaimer else "") + x[sect:]
        x = x[:start] + "".join(self.body) + tail
        open(self.doc_path, "w", encoding="utf8").write(x)
        rels_p = os.path.join(self.tmp, "word", "_rels", "document.xml.rels")
        rels = open(rels_p, encoding="utf8").read()
        add = "".join(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{nm}"/>'
                      for rid, nm in self.images)
        rels = rels.replace("</Relationships>", add + "</Relationships>")
        open(rels_p, "w", encoding="utf8").write(rels)
        ct_p = os.path.join(self.tmp, "[Content_Types].xml")
        ct = open(ct_p, encoding="utf8").read()
        ct = ct.replace("wordprocessingml.template.main+xml", "wordprocessingml.document.main+xml")
        open(ct_p, "w", encoding="utf8").write(ct)
        if os.path.exists(out_docx):
            os.remove(out_docx)
        with zipfile.ZipFile(out_docx, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(ct_p, "[Content_Types].xml")      # first entry, as Office expects
            for root, _, files in os.walk(self.tmp):
                for f in sorted(files):
                    full = os.path.join(root, f)
                    arc = os.path.relpath(full, self.tmp)
                    if arc != "[Content_Types].xml":
                        z.write(full, arc)
        return out_docx


def preview_copy(docx, out):
    """A copy for LibreOffice rendering checks only: LibreOffice mis-places the template's floating
    history box and mirrors tables in a section marked <w:bidi/>; Word renders the original correctly."""
    tmp = tempfile.mkdtemp(prefix="prev_")
    with zipfile.ZipFile(docx) as z:
        z.extractall(tmp)
    p = os.path.join(tmp, "word", "document.xml")
    x = open(p, encoding="utf8").read()
    x = re.sub(r"<w:tblpPr [^>]*/>", "", x).replace("<w:bidi/>", "")
    open(p, "w", encoding="utf8").write(x)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(tmp, "[Content_Types].xml"), "[Content_Types].xml")
        for root, _, files in os.walk(tmp):
            for f in sorted(files):
                full = os.path.join(root, f)
                arc = os.path.relpath(full, tmp)
                if arc != "[Content_Types].xml":
                    z.write(full, arc)
    return out
