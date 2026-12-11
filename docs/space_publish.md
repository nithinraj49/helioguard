# Publishing the HelioGuard storm replay as a Hugging Face Space

Nothing has been uploaded. This is a list for you to follow by hand. The Space is a **static** page (no server code runs): the folder
`space/` is built from `demo/` by `scripts/build_space.py` and contains only the page, its data files, the vendored libraries with their
licence files, and a `README.md` with the Hugging Face front matter.

HelioGuard recommends; a person decides. Everything on the page is illustrative.

## 0. Before you start (on your machine)

1. From the repository root, rebuild and verify the folder:
   ```
   python scripts/build_space.py
   python scripts/build_space.py --check        # must print "up to date"
   python scripts/build_space.py --links        # must end with: links that are not the repository, LICENSE or THIRD_PARTY.md: none
   ```
2. Run the audit (needs Playwright and Edge or Chrome; it serves `space/` itself):
   ```
   python -m pytest tests/test_phase8_space.py -o addopts="" -q -s
   ```
   It checks file sizes, secrets, paths and user names, orbital-data patterns, licences, the claims lint, no network requests, no console
   errors, and prints every link.
3. List what will be uploaded and read it once: `dir space` (or `ls -lR space`). Expected top level, and nothing else:
   `index.html`, `README.md`, `assets/`, `data/`, `vendor/` (19 files in total at the time of writing).
4. Check that the repository the page links to is public and has the files it points at. Open these signed out (a private window):
   - `https://github.com/nithinraj49/helioguard`
   - `https://github.com/nithinraj49/helioguard/blob/main/LICENSE`
   - `https://github.com/nithinraj49/helioguard/blob/main/THIRD_PARTY.md`

   (They returned HTTP 200 without sign-in when the package was built; check again on the day.)

## 1. Create the Space, PRIVATE first

Suggested name: **`Nithin2999/helioguard-storm-replay`**.

Website:
1. Go to <https://huggingface.co/new-space> while signed in.
2. Owner `Nithin2999`, Space name `helioguard-storm-replay`.
3. License: `apache-2.0`. SDK: **Static**. Template: Blank.
4. Visibility: **Private**. Create the Space.

Command line (alternative; use a token from your own environment, never paste a token into a file or a notebook):
```
hf auth login                      # or set HF_TOKEN in the environment first
hf repo create Nithin2999/helioguard-storm-replay --repo-type space --space_sdk static --private
```
Use a **new** Space. Do not reuse the existing private model repositories (they hold checkpoints and logs).

## 2. Upload the `space/` folder

Website: open the Space, **Files** tab, **Add file** then **Upload files**, and drag in the **contents** of `space/` (so `index.html` and
`README.md` end up at the root, with the `assets`, `data` and `vendor` folders beside them). Commit to `main`.
The web uploader keeps folder structure when you drag folders in; confirm in the Files tab that `vendor/three/three.min.js` and
`vendor/fonts/*.woff2` are present.

Command line:
```
hf upload Nithin2999/helioguard-storm-replay space . --repo-type space --commit-message "HelioGuard storm replay (static page)"
```
(`space` is the local folder, `.` is the destination at the root of the Space.)

Never upload: `.env` or any `.env.*` file, tokens, `.cache/`, `results/phase6/local/`, adapters or checkpoints, `tasks/`, raw data, or anything outside `space/`.

## 3. Checks while the Space is still private

Open the Space (you are signed in as the owner) and wait for it to show the page.
1. The page loads with no blank areas. The 3D globe button works (or is disabled with a one-line note if your browser has no WebGL).
2. Open the browser developer tools, **Network** tab, reload: every request is to the Space itself. No request goes to a CDN, a font service or any other site. The **Console** shows no errors.
3. Read the first screen: it says this is a model replay for illustration, not a prediction and not a statement about the real February 2022 satellite losses, and "Recommendation only; a person decides." is visible.
4. The x1.5 case carries the label "illustrative multiplier, not the measured storm" wherever it is shown.
5. Open **Under the hood**: it states that SFT only matches the rule-based plan (Gate B failed), that GVPO arm A showed no demonstrated improvement (G2, G4 and G5 failed), that QAOA found no quantum advantage, and that the hybrid QNN failed its gates.
6. Footer: the NRLMSIS non-commercial notice (applies to other HelioGuard code, not this page), the Space-Track notice, the Kp credit (GFZ Potsdam, Matzka et al. 2021), and the three links (source code, licence, third-party notices) open the public repository pages.
7. Click **Copy briefing** and paste it somewhere: it matches the text on the page, and the real-index sentence reads "about 1.34 times at the peak at one grid point and about 1.13 times at the peak averaged around the orbit".
8. Space **Settings**: license shows `apache-2.0`; no secrets or variables are set; no linked storage.
9. Files tab: no file you did not intend to upload. Download `README.md` and confirm the front matter (`title: HelioGuard storm replay`, `sdk: static`, `app_file: index.html`, `license: apache-2.0`).

## 4. Switching to public

Only after every check above passes **and** the repository release items in `docs/release_audit.md` are settled (the licence, the third-party
notices and the fixes listed there are already in the repository; confirm nothing new has been added since):
1. Space **Settings**, **Change visibility**, **Public**. Note that a Space is a git repository: everything in its history becomes public, so if you
   ever uploaded something by mistake, delete the Space and create a fresh one instead of switching.
2. Open the public Space URL in a private window (signed out) and repeat checks 1 to 6 above.
3. If you add the Space link to the model cards or the README, do it in a separate commit and re-run the repository's tests.
4. If anything is wrong, switch the Space back to **Private** first, then fix it.

## 5. Updating later

Change `demo/`, re-run the tests, run `python scripts/build_space.py`, and upload again (`hf upload ... space .`). Never edit `space/` by hand:
`python scripts/build_space.py --check` and the audit test fail if it differs from a fresh build.
