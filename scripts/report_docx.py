"""Convert a report Markdown file in docs/report/ to .docx following the VKU report layout.

  experiments/embedding/.venv/bin/python scripts/report_docx.py docs/report/BAO_CAO_DO_AN.md

Needs markdown-it-py and Pillow (present in experiments/embedding/.venv), `soffice` and `pdftotext` on PATH.

Steps: Markdown -> HTML (images embedded) -> LibreOffice .docx, then the .docx XML is post-processed to match the VKU
guides (daotao.vku.udn.vn "Hướng dẫn trình bày khóa luận đồ án" and the "KTMT_Bao cao do an" template):
A4, margins top/bottom 2.5 cm, left 3 cm, right 2 cm; Times New Roman 13 pt, line spacing 1.5; front-matter pages
unnumbered, page 1 starts at MỞ ĐẦU; automatic table of contents, list of tables and list of figures (Word fields,
pre-filled with page numbers taken from a LibreOffice PDF render; Word refreshes them on open).
"""
import base64
import html as htmllib
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

from markdown_it import MarkdownIt
from PIL import Image

CSS = '''body { font-family: "Times New Roman"; font-size: 13pt; }
h1 { font-size: 16pt; text-align: center; page-break-before: always; }
h2 { font-size: 14pt; } h3 { font-size: 13pt; }
td, th { font-size: 11pt; vertical-align: top; }'''
TWIP_CM = 567
MARGINS = dict(top=1418, bottom=1418, left=1701, right=1134)          # 2.5 / 2.5 / 3 / 2 cm
TEXT_WIDTH = 11906 - MARGINS['left'] - MARGINS['right']
FIRST_MAIN = 'MỞ ĐẦU'                                                  # page numbering starts here
LISTS = {'MỤC LỤC': r' TOC \o "1-3" \h \z \u ', 'DANH MỤC BẢNG': r' TOC \h \z \t "Bang Caption,1" ',
         'DANH MỤC HÌNH': r' TOC \h \z \t "Hinh Caption,1" '}
CAPTION_STYLES = '''<w:style w:type="paragraph" w:customStyle="1" w:styleId="HinhCaption"><w:name w:val="Hinh Caption"/>
<w:basedOn w:val="BodyText"/><w:qFormat/><w:pPr><w:keepLines/><w:jc w:val="center"/></w:pPr><w:rPr><w:i/><w:iCs/></w:rPr></w:style>
<w:style w:type="paragraph" w:customStyle="1" w:styleId="BangCaption"><w:name w:val="Bang Caption"/>
<w:basedOn w:val="BodyText"/><w:qFormat/><w:pPr><w:keepNext/></w:pPr></w:style>'''
FOOTER = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:ftr '
          'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:pPr><w:jc w:val="center"/></w:pPr>'
          '<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
          '<w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>1</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r>'
          '</w:p></w:ftr>')
PARA = re.compile(r'<w:p\b[^>]*>.*?</w:p>', re.S)
TNR = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="Times New Roman" w:cs="Times New Roman"/>'


def image_tag(src: Path, alt: str) -> str:
    with Image.open(src) as im:
        w, h = im.size
    width = min(w, 300) if h / w > 1.4 else 600     # phone screenshots stay narrow; 600 px ~ the text width
    mime = 'image/jpeg' if src.suffix.lower() in ('.jpg', '.jpeg') else 'image/png'
    data = base64.b64encode(src.read_bytes()).decode()
    return f'<p align="center"><img src="data:{mime};base64,{data}" width="{width}" alt="{alt}"></p>'


def to_docx(md_path: Path, out_dir: Path) -> Path:
    md = MarkdownIt('commonmark', {'html': True}).enable('table')
    html = md.render(md_path.read_text(encoding='utf-8'))
    html = re.sub(r'<p><img src="([^"]+)" alt="([^"]*)" ?/?></p>',
                  lambda m: image_tag(md_path.parent / m.group(1), m.group(2)), html)
    html = html.replace('<table>', '<table border="1" cellspacing="0" cellpadding="4" width="100%">')
    html = re.sub(r'<p><em>(Hình [^<]*)', r'<p align="center"><em>\1', html)
    src = out_dir / f'{md_path.stem}.html'
    src.write_text(f'<html><head><meta charset="utf-8"><style>{CSS}</style></head><body>{html}</body></html>',
                   encoding='utf-8')
    subprocess.run(['soffice', '--headless', '--convert-to', 'docx:MS Word 2007 XML', '--outdir', str(out_dir), str(src)],
                   check=True, capture_output=True)
    return out_dir / f'{md_path.stem}.docx'


def text_of(para: str) -> str:
    return htmllib.unescape(''.join(re.findall(r'<w:t(?: [^>]*)?>([^<]*)</w:t>', para))).strip()


def style_of(para: str) -> str:
    m = re.search(r'<w:pStyle w:val="([^"]+)"', para)
    return m.group(1) if m else ''


def entries_of(doc: str):
    """(level, text) of every TOC / table / figure entry from MỞ ĐẦU on, in document order."""
    out, main = [], False
    for p in PARA.findall(doc):
        t, st = text_of(p), style_of(p)
        main = main or (st == 'Heading1' and t == FIRST_MAIN)
        if not main or not t:
            continue
        if st in ('Heading1', 'Heading2', 'Heading3'):
            out.append(('toc', int(st[-1]), t))
        elif re.match(r'Bảng \d+\.\d+\.', t):
            out.append(('table', 1, t))
        elif re.match(r'Hình \d+\.\d+\.', t):
            out.append(('figure', 1, t))
    return out


def field(instr: str, items) -> str:
    """A TOC-type field whose cached result lists `items` = [(level, text, page)]."""
    tab = f'<w:tabs><w:tab w:val="right" w:leader="dot" w:pos="{TEXT_WIDTH}"/></w:tabs>'
    begin = (f'<w:r><w:fldChar w:fldCharType="begin" w:dirty="true"/></w:r><w:r><w:instrText xml:space="preserve">'
             f'{instr}</w:instrText></w:r><w:r><w:fldChar w:fldCharType="separate"/></w:r>')
    items = items or [(1, 'Nhấn chuột phải, chọn Update Field để cập nhật.', '')]
    paras = []
    for i, (level, text, page) in enumerate(items):
        runs = (begin if i == 0 else '') + f'<w:r><w:t xml:space="preserve">{escape(text)}</w:t></w:r>'
        runs += f'<w:r><w:tab/></w:r><w:r><w:t>{page}</w:t></w:r>' if page != '' else ''
        runs += '<w:r><w:fldChar w:fldCharType="end"/></w:r>' if i == len(items) - 1 else ''
        paras.append(f'<w:p><w:pPr>{tab}<w:spacing w:before="0" w:after="60" w:line="300" w:lineRule="auto"/>'
                     f'<w:ind w:left="{(level - 1) * 284}"/></w:pPr>{runs}</w:p>')
    return ''.join(paras)


def section(footer: bool) -> str:
    m = MARGINS
    return ((f'<w:sectPr><w:footerReference w:type="default" r:id="rIdPageNum"/>' if footer else '<w:sectPr>')
            + f'<w:type w:val="nextPage"/><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="{m["top"]}" '
            f'w:right="{m["right"]}" w:bottom="{m["bottom"]}" w:left="{m["left"]}" w:header="709" w:footer="709" '
            f'w:gutter="0"/>' + ('<w:pgNumType w:fmt="decimal" w:start="1"/>' if footer else '')
            + '<w:cols w:space="720"/></w:sectPr>')


def finish(raw: Path, out: Path, pages=None):
    """Post-process LibreOffice's .docx into the VKU layout. `pages` maps entry index -> page number."""
    zin = zipfile.ZipFile(raw)
    parts = {n: zin.read(n) for n in zin.namelist()}
    doc = parts['word/document.xml'].decode()
    entries = entries_of(doc)
    pages = pages or {}
    lists = {'toc': [], 'table': [], 'figure': []}
    for i, (kind, level, text) in enumerate(entries):
        lists[kind].append((level, text, pages.get(i, '')))
    kind_of = {'MỤC LỤC': 'toc', 'DANH MỤC BẢNG': 'table', 'DANH MỤC HÌNH': 'figure'}

    pieces, pos, skipping, main = [], 0, False, False
    for m in PARA.finditer(doc):
        p, t, st = m.group(0), text_of(m.group(0)), style_of(m.group(0))
        pieces.append(doc[pos:m.start()])
        pos = m.end()
        if st == 'Heading1':
            skipping = False
            if t == FIRST_MAIN and not main:
                main = True
                pieces.append(f'<w:p><w:pPr>{section(False)}</w:pPr></w:p>')   # ends the unnumbered front matter
            if not main:   # front-matter titles stay out of the table of contents
                p = re.sub(r'(<w:pPr>(?:(?!</w:pPr>).)*?)(<w:rPr>|</w:pPr>)', r'\1<w:outlineLvl w:val="9"/>\2', p, count=1, flags=re.S)
            pieces.append(p)
            if t in LISTS:
                pieces.append(field(LISTS[t], lists[kind_of[t]]))
                skipping = True
            continue
        if skipping:            # the Markdown placeholder list under MỤC LỤC / DANH MỤC
            continue
        if main and re.match(r'Bảng \d+\.\d+\.', t):
            p = re.sub(r'<w:pStyle w:val="[^"]+"/>', '<w:pStyle w:val="BangCaption"/>', p, count=1)
        elif main and re.match(r'Hình \d+\.\d+\.', t):
            p = re.sub(r'<w:pStyle w:val="[^"]+"/>', '<w:pStyle w:val="HinhCaption"/>', p, count=1)
        pieces.append(p)
    pieces.append(doc[pos:])
    doc = ''.join(pieces)
    doc = re.sub(r'<w:sectPr>(?:(?!<w:sectPr>).)*</w:sectPr>(\s*</w:body>)', lambda m: section(True) + m.group(1), doc,
                 flags=re.S)
    parts['word/document.xml'] = doc.encode()

    st = parts['word/styles.xml'].decode()
    st = re.sub(r'<w:rFonts [^>]*/>', TNR, st)
    st = st.replace('w:lineRule="auto" w:line="336"', 'w:lineRule="auto" w:line="360"')      # 1.5 lines
    st = re.sub(r'(w:styleId="BodyText">.*?<w:spacing w:before="0" w:after=")283(")', r'\g<1>120\2', st, flags=re.S)
    st = re.sub(r'(w:styleId="TableContents">.*?<w:pPr>)', r'\1<w:spacing w:before="20" w:after="20" w:line="264" '
                r'w:lineRule="auto"/>', st, count=1, flags=re.S)
    st = re.sub(r'(w:styleId="Heading1">.*?<w:pPr>.*?)(</w:pPr>)', r'\1<w:outlineLvl w:val="0"/>\2', st, count=1, flags=re.S)
    st = st.replace('</w:styles>', CAPTION_STYLES + '</w:styles>')
    parts['word/styles.xml'] = st.encode()

    se = parts['word/settings.xml'].decode()
    se = se.replace('<w:view w:val="web"/>', '<w:view w:val="print"/>').replace('<w:compat>', '<w:updateFields w:val="true"/><w:compat>', 1)
    parts['word/settings.xml'] = se.encode()
    parts['word/footer1.xml'] = FOOTER.encode()
    rels = parts['word/_rels/document.xml.rels'].decode()
    parts['word/_rels/document.xml.rels'] = rels.replace('</Relationships>', '<Relationship Id="rIdPageNum" Type="http://'
        'schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/></Relationships>').encode()
    ct = parts['[Content_Types].xml'].decode()
    parts['[Content_Types].xml'] = ct.replace('</Types>', '<Override PartName="/word/footer1.xml" ContentType="application/'
        'vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/></Types>').encode()
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as zout:
        for name in zin.namelist() + ['word/footer1.xml']:
            zout.writestr(name, parts[name])
    return entries


def page_numbers(docx: Path, entries, tmp: Path):
    """Render with LibreOffice and find the printed page (1 = MỞ ĐẦU) of every entry, in order."""
    subprocess.run(['soffice', '--headless', '--convert-to', 'pdf', '--outdir', str(tmp), str(docx)], check=True,
                   capture_output=True)
    text = subprocess.run(['pdftotext', '-layout', str(tmp / f'{docx.stem}.pdf'), '-'], check=True,
                          capture_output=True, text=True).stdout
    norm = lambda s: re.sub(r'\s+', ' ', s).strip()   # noqa: E731
    pdf_pages = [norm(pg) for pg in text.split('\f')]
    found, at, first = {}, 0, None
    for i, (_, _, t) in enumerate(entries):
        key = norm(t)[:40]
        for k in range(at, len(pdf_pages)):
            if key in pdf_pages[k] and (first is not None or norm(t) == FIRST_MAIN):
                first = k if first is None else first
                found[i], at = k - first + 1, k
                break
    return found


def convert(md_path: Path) -> Path:
    out = md_path.with_suffix('.docx')
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        raw = to_docx(md_path, tmp)
        draft = tmp / 'draft.docx'
        entries = finish(raw, draft)
        pages = page_numbers(draft, entries, tmp)
        finish(raw, out, pages)
        missing = [entries[i][2][:50] for i in range(len(entries)) if i not in pages]
        if missing:
            print('No page found for:', missing)
    return out


if __name__ == '__main__':
    for arg in sys.argv[1:]:
        print('Wrote', convert(Path(arg)))
