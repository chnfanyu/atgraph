"""Build the cover and linked documentation with python tools/build_cover.py OUTPUT."""

import argparse
import base64
import json
import re
import shutil
import subprocess
import sys
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
REPOSITORY_FILES = ("CONTRIBUTING.md", "LICENSE", "THIRD_PARTY_NOTICES.md", "CITATION.cff")
MARKED = re.compile(r"(<!--n:([a-zA-Z_0-9]+)-->).*?(<!--/n-->)", re.S)


def build(output):
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as cache:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "sphinx",
                "-W",
                "--keep-going",
                "-q",
                "-b",
                "html",
                "-d",
                cache,
                str(DOCS),
                str(output / "documentation"),
            ],
            check=True,
        )

    files = output / "files"
    files.mkdir(exist_ok=True)
    for name in REPOSITORY_FILES:
        original = ROOT / name
        shutil.copyfile(original, files / name)
        content = escape(original.read_text(encoding="utf-8"))
        (files / f"{name}.html").write_text(
            f'<!doctype html><html lang="en"><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{name} | ATGraph</title>"
            "<style>:root{color-scheme:light dark}body{max-width:76ch;margin:2rem auto;padding:0 1rem;"
            "font:1rem/1.5 system-ui}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>"
            f'<main><a href="../index.html">ATGraph</a><h1>{name}</h1>'
            f'<a href="{name}" download>Download original file</a><pre>{content}</pre></main></html>\n',
            encoding="utf-8",
        )

    numbers = json.loads((DOCS / "numbers.json").read_text())["numbers"]
    template = (DOCS / "_cover" / "index.html").read_text(encoding="utf-8")
    # A browser opened from disk may restrict fonts loaded from a second file.
    face = (DOCS / "_static" / "fonts" / "overpass.woff2").read_bytes()
    font_url = "data:font/woff2;base64," + base64.b64encode(face).decode("ascii")
    template = template.replace("documentation/_static/fonts/overpass.woff2", font_url)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    license_section = readme.split("\n## License\n", 1)[1].split("\n## ", 1)[0]
    license_html = MarkdownIt().render(license_section).strip()
    for name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
        license_html = license_html.replace(f'href="{name}"', f'href="files/{name}.html"')
    template = template.replace("<!-- readme-license -->", license_html)
    page = MARKED.sub(lambda m: m[1] + escape(numbers[m[2]]["text"]) + m[3], template)
    (output / "index.html").write_text(page, encoding="utf-8")
    with ZipFile(output / "ATGraph_GitHub_README.zip", "w", ZIP_DEFLATED) as bundle:
        for name in ("README.md", *REPOSITORY_FILES):
            bundle.write(ROOT / name, name)
        for file in sorted(DOCS.rglob("*")):
            rel = file.relative_to(DOCS)
            if any(part in {"_build", "_cover", "__pycache__"} for part in rel.parts):
                continue
            if file.is_file():
                bundle.write(file, "docs/" + rel.as_posix())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    target = parser.parse_args().output.resolve()
    if target.is_relative_to(ROOT) and not target.is_relative_to(DOCS / "_build"):
        parser.error("Choose an output outside the source tree or under docs/_build.")
    build(target)
