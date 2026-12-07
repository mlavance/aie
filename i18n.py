"""
Translation support for the Streamlit app, built on Python's standard gettext.

How it works
------------
* Text in webtest.py is wrapped in _("..."). With no translation installed,
  _() returns the English text unchanged.
* Translations live in  locales/<lang>/LC_MESSAGES/messages.mo  (compiled
  from messages.po). Any language folder that has a compiled .mo file shows
  up in the language picker automatically; nothing in the code needs to
  change to add a language.
* The language can be preselected with a URL parameter, e.g. ?lang=es

See TRANSLATING.md for the steps to add or update a language.
"""

import gettext
from pathlib import Path

import streamlit as st

DOMAIN = "messages"
LOCALE_DIR = Path(__file__).resolve().parent / "locales"
DEFAULT_LANG = "en"  # language the source strings are written in

# Display names for the picker. A language missing from this table is still
# usable; it is just shown by its code. Add a line here for a nicer label.
LANGUAGE_NAMES = {
    "en": "English",
    "es": "Español",
    "fr": "Français",
    "de": "Deutsch",
    "pt": "Português",
    "zh": "中文",
    "ja": "日本語",
    "ko": "한국어",
    "vi": "Tiếng Việt",
    "tl": "Tagalog",
    "ar": "العربية",
    "hi": "हिन्दी",
}

_SESSION_KEY = "lang"
_CHANGED_KEY = "_lang_changed"


def available_languages():
    """English plus every language that has a compiled messages.mo file."""
    langs = [DEFAULT_LANG]
    if LOCALE_DIR.is_dir():
        for mo in sorted(LOCALE_DIR.glob(f"*/LC_MESSAGES/{DOMAIN}.mo")):
            code = mo.parent.parent.name
            if code not in langs:
                langs.append(code)
    return langs


@st.cache_resource
def _translations(lang):
    # fallback=True: an unknown language or missing file just gives English.
    return gettext.translation(
        DOMAIN, localedir=str(LOCALE_DIR), languages=[lang], fallback=True
    )


def init_language():
    """Pick the session language once: ?lang=xx if available, else English."""
    if _SESSION_KEY not in st.session_state:
        requested = (st.query_params.get("lang") or "").strip()
        st.session_state[_SESSION_KEY] = (
            requested if requested in available_languages() else DEFAULT_LANG
        )


def current_language():
    return st.session_state.get(_SESSION_KEY, DEFAULT_LANG)


def _(message):
    """Translate a message into the current session language."""
    return _translations(current_language()).gettext(message)


def ngettext(singular, plural, n):
    """Plural-aware translation, e.g. ngettext("{n} day", "{n} days", n)."""
    return _translations(current_language()).ngettext(singular, plural, n)


def N_(message):
    """Mark a string for extraction without translating it yet.

    Use for strings defined in other modules or data tables; translate them
    later at the point of display with _(value).
    """
    return message


def _on_language_change(widget_key):
    st.session_state[_SESSION_KEY] = st.session_state[widget_key]
    st.query_params["lang"] = st.session_state[widget_key]
    st.session_state[_CHANGED_KEY] = True


def language_selector(key="language_selector", container=None):
    """Render a language picker. Hidden when only English is installed.

    Returns True if the language was changed on this run. Callers inside a
    dialog or fragment should then call st.rerun() so the whole page,
    including titles set outside the fragment, is redrawn in the new language.
    """
    langs = available_languages()
    if len(langs) < 2:
        return False
    container = container or st
    # Keep the widget in sync with the session language (set before creation).
    st.session_state[key] = current_language()
    container.selectbox(
        "Language / Idioma / Langue",  # deliberately not translated
        options=langs,
        format_func=lambda code: LANGUAGE_NAMES.get(code, code),
        key=key,
        on_change=_on_language_change,
        args=(key,),
    )
    return st.session_state.pop(_CHANGED_KEY, False)
