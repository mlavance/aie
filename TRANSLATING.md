# Translating the website

The Streamlit app (`webtest.py`) uses Python's built-in **gettext**, so no extra
packages are needed at runtime. Every piece of text the user sees is wrapped in
`_("...")`. When no translation exists for a string, the English text is shown.

## Files

| File | Purpose |
|---|---|
| `i18n.py` | Loads translations, provides `_()`, and draws the language picker |
| `translations.py` | Helper commands to extract, add, update and compile translations |
| `locales/messages.pot` | Template of every translatable string (generated, don't edit by hand) |
| `locales/<lang>/LC_MESSAGES/messages.po` | The translations for one language (edit this) |
| `locales/<lang>/LC_MESSAGES/messages.mo` | Compiled version the app reads (generated) |

The helper needs the GNU gettext tools: `apt install gettext`, `brew install gettext`,
or on Windows the [gettext binaries](https://mlocati.github.io/articles/gettext-iconv-windows.html).
You can also edit and compile `.po` files with [Poedit](https://poedit.net/),
which saves the `.mo` for you.

## Add a new language

```bash
python translations.py add es        # creates locales/es/LC_MESSAGES/messages.po
# translate: fill in each msgstr "" in that file
python translations.py compile       # creates messages.mo
```

Restart the app. A language picker appears in the sidebar and in the opening
popup once there is at least one language besides English. You can also link
straight to a language with `?lang=es`. To show a friendly name in the picker
instead of the code, add it to `LANGUAGE_NAMES` in `i18n.py` (common ones are
already there).

Commit both the `.po` and the `.mo` files, since the deployed app reads the `.mo`.

## After changing text in the app

```bash
python translations.py update        # re-extracts strings and merges them into every .po
# translate any new or "fuzzy" entries
python translations.py compile
python translations.py status        # shows how many strings each language has done
```

Untranslated and fuzzy entries simply show in English until they're filled in.

## Writing translatable code

* Wrap user-facing text: `st.button(_("Load NDVI history"))`
* Don't put f-strings inside `_()`. Use named placeholders so translators can
  reorder them:
  `_("Simulate {n} Timesteps").format(n=timestep)`
  In the `.po` file the placeholder names must stay the same, e.g.
  `msgstr "Simular {n} pasos de tiempo"`. `compile` checks this.
* Keep whole sentences in one string; don't build sentences from pieces.
* Text that lives in another module or a data table (like
  `ndvi_history.METHOD_NAMES`) can be marked with `N_("...")` so it's
  extracted, then translated where it's displayed with `_(value)`.
* Give widgets whose label is translated a fixed `key=` so their values
  survive a language switch.
* Leave a note for translators with a comment directly above the string:
  `# Translators: "k" is the forecast horizon in days`
* If you add another Python file with `_()` strings, add it to `SOURCES` in
  `translations.py`.
