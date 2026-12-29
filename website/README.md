# The strideo.org website: which file to edit

Run it with `python -m website`, open http://127.0.0.1:5000, and reload the
page after each change. There is nothing to build.

| To change | Edit |
|---|---|
| The words on a page | its file in `templates/`: `home.html`, `film.html`, `test.html`, `about.html`, `analyse.html`, `results.html` (before a clip is analysed), `results_content.html` (after) |
| The menu, the contact email, the link to the code | `content.py` |
| The research paper | `docs/research/strideo_methodology_paper.md`, then run `scripts/build_paper_pdf.py`; the site shows the PDF it makes |
| A number (accuracy, or the example run) | `figures.py`. An accuracy figure changes in our table of measured results first |
| The colours, the fonts, the spacing | the list at the top of `static/css/style.css` |
| The top bar or the footer | `templates/layout.html` |
| The dark band that ends each page, the accuracy bars, the photo | `templates/parts.html` |
| The privacy, terms and cookies texts | `app/assets/legal/`, shared with the live app; the sentences that differ here are in `legal.py` |
| The contact form | its boxes in `about.html`, the rest in `contact.py` and `static/js/about.js` |
| The question about statistics, and what is counted | the words in `layout.html`, the rest in `static/js/analytics.js` |
| The lanes, shoes and events on offer, the size limit, the consent text, the warnings about a clip | `clips.py` |
| The names of the analysis stages, how many clips run at once | `visits.py` |
| What the runner's form accepts | `runner_form.py`, with its boxes in `analyse.html` |
| How uploading and waiting behave | `static/js/analyse.js` |
| Which numbers Results shows, their names, units and explanations | `results.py` |
| How the PDF looks | `report.py`; its words come from `results.py` |
| What a saved results file holds, and how one is read | `saved.py` |
| The player on Results | `static/js/player.js`; the tabs, saving and the second method are in `static/js/results.js` |
| The home page's scroll story | `static/js/home.js` |
| The track plan and the checklist | `static/js/film.js` (the checklist's items are in `film.html`) |
| What appears while scrolling | `static/js/site.js` |
| How the runner is drawn | `static/js/runner.js` |

**To add a page:** copy a short template such as `about.html`, add a function
for it in `pages.py`, and add a line to `MENU` in `content.py` if it belongs in
the menu.

**Before sharing a change** (the tests are in the development copy): `python -m pytest tests/test_website.py
tests/test_website_analyse.py tests/test_website_results.py
tests/test_website_saved.py tests/test_website_contact.py`. They open every page, follow every link, check
the numbers against the ledger, and check that clips need consent, stay private
and are really deleted.

**The analysis** is the live app's own code, reached only through `engine.py`.
Visits are kept in memory, so the site runs as one process with threads
(`wsgi.py`, started by `docker-entrypoint.sh`).

**To try it on a phone:** `python -m website --wifi` prints the address to open
on a phone that is on the same Wi-Fi.

**To put this site on the server:** set the server variable `STRIDEO_SITE` to
`website` and restart. Remove it to return to the Streamlit site.

Other people's work in `static/`: the GSAP animation library
(`js/vendor/`, GreenSock's standard licence, named in each file) and the fonts
Archivo and Source Sans 3 (`fonts/`, Open Font License, texts beside them).
Two scripts come from other companies: Google's spam check, when a visitor opens
the contact form, and Microsoft Clarity, after a visitor chooses "Allow". Every
page needs to say the same in the privacy and cookie policies.

**Settings on the server** (never in these files): `resend_api_key`,
`contact_to`, `recaptcha_site_key` and `recaptcha_secret_key` for the contact
form, which is hidden without them; `CLARITY_PROJECT_ID`; and
`STRIDEO_USAGE_COUNT` and `STRIDEO_SOURCE_LOG` for the anonymous counts.
