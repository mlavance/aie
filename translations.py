#!/usr/bin/env python3
"""
Helper for managing the website's gettext translations.

Requires the GNU gettext command-line tools (xgettext, msginit, msgmerge,
msgfmt):  apt install gettext  |  brew install gettext  |  on Windows, the
gettext binaries from https://mlocati.github.io/articles/gettext-iconv-windows.html

Usage
-----
  python translations.py extract        # rebuild locales/messages.pot from the code
  python translations.py add es         # start a new language (creates its .po file)
  python translations.py update         # merge new/changed strings into every .po
  python translations.py compile        # build the .mo files the app reads
  python translations.py status         # show how complete each language is

Typical flow after editing text in the app:  extract -> update -> (translate) -> compile
"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCALE_DIR = ROOT / "locales"
DOMAIN = "messages"
POT = LOCALE_DIR / f"{DOMAIN}.pot"

# Python files that contain _("...") strings shown in the website.
SOURCES = ["webtest.py"]


def _require(tool):
    if shutil.which(tool) is None:
        sys.exit(f"'{tool}' not found. Install the GNU gettext tools (see the "
                 f"top of this file).")


def _run(*args):
    print("$", " ".join(str(a) for a in args))
    subprocess.run([str(a) for a in args], check=True, cwd=ROOT)


def _po_files():
    return sorted(LOCALE_DIR.glob(f"*/LC_MESSAGES/{DOMAIN}.po"))


def extract():
    _require("xgettext")
    LOCALE_DIR.mkdir(exist_ok=True)
    _run(
        "xgettext",
        "--language=Python",
        "--from-code=UTF-8",
        "--keyword=_", "--keyword=N_", "--keyword=ngettext:1,2",
        "--add-comments=Translators:",
        "--sort-by-file",
        "--package-name=AIE crop SIR simulation",
        f"--output={POT.relative_to(ROOT)}",
        *SOURCES,
    )


def add(lang):
    if not re.fullmatch(r"[a-z]{2,3}(_[A-Z]{2})?", lang):
        sys.exit(f"'{lang}' does not look like a language code (e.g. es, fr, pt_BR).")
    _require("msginit")
    if not POT.exists():
        extract()
    po = LOCALE_DIR / lang / "LC_MESSAGES" / f"{DOMAIN}.po"
    if po.exists():
        sys.exit(f"{po.relative_to(ROOT)} already exists; use 'update' instead.")
    po.parent.mkdir(parents=True, exist_ok=True)
    _run("msginit", "--no-translator", f"--locale={lang}",
         f"--input={POT.relative_to(ROOT)}", f"--output-file={po.relative_to(ROOT)}")
    print(f"\nCreated {po.relative_to(ROOT)}. Fill in the msgstr lines, then run:"
          f"\n  python translations.py compile")


def update():
    _require("msgmerge")
    extract()
    for po in _po_files():
        _run("msgmerge", "--update", "--backup=none", po.relative_to(ROOT),
             POT.relative_to(ROOT))


def compile_all():
    _require("msgfmt")
    pos = _po_files()
    if not pos:
        print("No languages yet. Add one with: python translations.py add <code>")
    for po in pos:
        # --check validates {placeholders} and headers; untranslated and fuzzy
        # entries are left out of the .mo and fall back to English.
        _run("msgfmt", "--check", "--output-file",
             po.with_suffix(".mo").relative_to(ROOT), po.relative_to(ROOT))


def status():
    _require("msgfmt")
    for po in _po_files():
        lang = po.parent.parent.name
        result = subprocess.run(
            ["msgfmt", "--statistics", "--output-file=/dev/null" if sys.platform != "win32"
             else "--output-file=NUL", str(po)],
            capture_output=True, text=True,
        )
        print(f"{lang}: {result.stderr.strip()}")


COMMANDS = {"extract": extract, "update": update, "compile": compile_all,
            "status": status}

if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "add":
        add(sys.argv[2])
    elif len(sys.argv) == 2 and sys.argv[1] in COMMANDS:
        COMMANDS[sys.argv[1]]()
    else:
        sys.exit(__doc__)
