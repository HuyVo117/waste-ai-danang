"""Convert a report Markdown file in docs/report/ to .docx (HTML with embedded images -> LibreOffice).

  experiments/embedding/.venv/bin/python scripts/report_docx.py docs/report/BAO_CAO_DO_AN.md

Needs markdown-it-py and Pillow (present in experiments/embedding/.venv) and `soffice` on PATH. Each top-level
heading starts a new page; headings map to Word's Heading 1-3 so Word can build the table of contents.
"""
import base64
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from markdown_it import MarkdownIt
from PIL import Image

CSS = '''body { font-family: "Times New Roman"; font-size: 13pt; line-height: 1.4; }
h1 { font-size: 16pt; text-align: center; page-break-before: always; }
h2 { font-size: 14pt; } h3 { font-size: 13pt; }
td, th { font-size: 11pt; vertical-align: top; }
p.caption { text-align: center; font-style: italic; }
div.cover p { text-align: center; }'''


def image_tag(src: Path, alt: str) -> str:
    with Image.open(src) as im:
        w, h = im.size
    width = min(w, 300) if h / w > 1.4 else 600     # phone screenshots stay narrow; 600 px ~ the text width
    mime = 'image/jpeg' if src.suffix.lower() in ('.jpg', '.jpeg') else 'image/png'
    data = base64.b64encode(src.read_bytes()).decode()
    return f'<p align="center"><img src="data:{mime};base64,{data}" width="{width}" alt="{alt}"></p>'


def convert(md_path: Path) -> Path:
    md = MarkdownIt('commonmark', {'html': True}).enable('table')
    html = md.render(md_path.read_text(encoding='utf-8'))
    html = re.sub(r'<p><img src="([^"]+)" alt="([^"]*)" ?/?></p>',
                  lambda m: image_tag(md_path.parent / m.group(1), m.group(2)), html)
    cover_end = html.find('</div>')     # LibreOffice ignores class CSS: centre the cover paragraphs explicitly
    if html.startswith('<div class="cover">') and cover_end > 0:
        html = html[:cover_end].replace('<p>', '<p align="center">') + html[cover_end:]
    html = html.replace('<table>', '<table border="1" cellspacing="0" cellpadding="4" width="100%">')
    html = re.sub(r'<p><em>(Hình [^<]*)', r'<p align="center"><em>\1', html)
    doc = f'<html><head><meta charset="utf-8"><style>{CSS}</style></head><body>{html}</body></html>'
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / f'{md_path.stem}.html'
        src.write_text(doc, encoding='utf-8')
        subprocess.run(['soffice', '--headless', '--convert-to', 'docx:MS Word 2007 XML', '--outdir', str(md_path.parent),
                        str(src)], check=True, capture_output=True)
    return md_path.with_suffix('.docx')


if __name__ == '__main__':
    for arg in sys.argv[1:]:
        print('Wrote', convert(Path(arg)))
