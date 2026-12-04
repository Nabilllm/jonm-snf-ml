# Publishing this repository on GitHub and Zenodo

Step-by-step guide to meet the reviewers' Code Availability requirement:

> *"The authors are requested to provide a publicly accessible repository containing the complete source code, preprocessing scripts, model configurations, hyperparameter optimisation procedures for GWO and WOA, and evaluation scripts."*

By the end of this guide you will have:

1. A public GitHub repository at `https://github.com/Nabilllm/jonm-snf-ml`
2. A versioned release (`v1.0.0`) tied to the manuscript revision
3. A Zenodo archival DOI you can cite in the paper

Estimated time: 20–25 minutes.

---

## 0. One-time prerequisites

- A GitHub account. Sign up at https://github.com if you don't already have one.
- Git installed locally (`git --version` should print something).
- *(Optional)* The GitHub CLI `gh` — makes repository creation a one-liner. Install from https://cli.github.com/.
- A Zenodo account (free; sign in with your GitHub account for easiest linking) — https://zenodo.org.

---

## 1. Unzip this bundle somewhere clean

```bash
unzip JONM_Code_Repository.zip
cd jonm-snf-ml
```

Everything referenced below is inside the `jonm-snf-ml/` folder.

---

## 2. Initialise a local Git repository

```bash
git init
git branch -M main
git add .
git status      # sanity check — the data/ folder's CSVs must NOT appear (gitignore handles this)
git commit -m "Initial public release — JONM manuscript 9981724 Revision 1"
```

The `.gitignore` file already excludes any CSV in `data/`, all `__pycache__/`, the virtual environment, and pipeline outputs — so even if you've already run the pipeline locally, nothing sensitive is committed.

---

## 3. Create the GitHub repository and push

### Option A — with the GitHub CLI (recommended)

```bash
gh auth login                                 # one-time; follow the browser prompts
gh repo create jonm-snf-ml --public \
    --source=. --remote=origin \
    --description "Explainable Metaheuristic ANN for SNF Cost & LOS — JONM 9981724" \
    --push
```

That single command creates the repo, sets `origin`, and pushes `main` in one go.

### Option B — through the GitHub website

1. Go to https://github.com/new
2. Repository name: **`jonm-snf-ml`**
3. Description: *Explainable Metaheuristic ANN for SNF Cost & LOS — JONM 9981724*
4. Visibility: **Public**
5. Leave every initialisation option off (we already have `README`, `.gitignore`, `LICENSE` locally).
6. Click **Create repository**.
7. Copy the `git remote add origin ...` URL GitHub shows you, then in your terminal:

```bash
git remote add origin https://github.com/Nabilllm/jonm-snf-ml.git
git push -u origin main
```

---

## 4. Fill in the three placeholders in the README and the CITATION file

Open `README.md` and `CITATION.cff` and replace `Nabilllm` with your actual GitHub username. Then:

```bash
git add README.md CITATION.cff
git commit -m "Set public repository URL"
git push
```

---

## 5. Tag the release matched to the manuscript revision

```bash
git tag -a v1.0.0 -m "Manuscript ID 9981724 — Revision 1 submitted to Journal of Nursing Management"
git push origin v1.0.0
```

On GitHub this tag will appear under **Releases → Tags**. Convert it into a formal release:

- https://github.com/Nabilllm/jonm-snf-ml/releases/new?tag=v1.0.0
- Title: `v1.0.0 — Revision 1 submission`
- Description: paste the three-line "Summary of Principal Changes" from the response letter
- Click **Publish release**

---

## 6. Mint a Zenodo DOI (one-time, automatic from here on)

1. Go to https://zenodo.org/account/settings/github/
2. Sign in with your GitHub account (if not already).
3. Find `Nabilllm/jonm-snf-ml` in the list of repositories and flip the switch to **ON**.
4. Trigger a new release on GitHub by making a trivial change and tagging `v1.0.1`, or by simply re-publishing the `v1.0.0` release — Zenodo only picks up releases created *after* you flip the switch. The cleanest path is to make a tiny README update, commit, tag `v1.0.1`, and push:

```bash
echo "" >> README.md
git add README.md
git commit -m "Trigger Zenodo deposition"
git tag -a v1.0.1 -m "Zenodo deposition trigger"
git push && git push origin v1.0.1
```

5. Within a minute or two, Zenodo will create an archive and assign a DOI of the form `10.5281/zenodo.XXXXXXX`. Find it at https://zenodo.org/account/settings/github/repository/Nabilllm/jonm-snf-ml .

---

## 7. Update the manuscript and CITATION.cff with the real DOI

Replace every occurrence of `10.5281/zenodo.XXXXXXX` with the real DOI:

- `README.md` (citation block)
- `CITATION.cff` (`doi:` field)
- Section 4.12 of the manuscript (Software, Reproducibility, and Code Availability)
- Data and Code Availability Statement in the back matter
- The response-to-reviewers letter's R2.11 and Code Availability sections

Commit and push the README and CITATION updates:

```bash
git add README.md CITATION.cff
git commit -m "Record Zenodo DOI"
git push
```

---

## 8. Verify everything works from a clean environment

Pretend you are a reviewer. On a clean machine (or in a fresh virtual environment):

```bash
git clone https://github.com/Nabilllm/jonm-snf-ml.git
cd jonm-snf-ml
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Download the two CMS CSVs per data/README.md, place them in data/
python run_all.py --config configs/default.yaml --skip-metaheuristic --skip-shap   # quick smoke
pytest tests/
```

If both commands complete without error, the repository is ready to cite in your revision.

---

## 9. What to paste into the revision submission portal

In the "Data and Code Availability" box of the Wiley submission system, paste:

> The analytical pipeline — including preprocessing, 17 model implementations, GWO and WOA optimisation routines, nested cross-validation runner, SHAP explainer, evaluation scripts, sensitivity analyses, and a step-by-step companion notebook — is publicly available at `https://github.com/Nabilllm/jonm-snf-ml` and archived with DOI `10.5281/zenodo.XXXXXXX`. The complete pipeline can be executed from a clean Python 3.11 environment in approximately 45 minutes on a 4-core CPU with `python run_all.py --config configs/default.yaml`. Pinned library versions, enumerated random seeds, and step-by-step reproduction instructions are included in the repository. The CMS SNF Public Use File is openly available from `https://data.cms.gov/`.

---

## Troubleshooting

**"Permission denied (publickey)" when pushing.**
Either set up an SSH key (https://docs.github.com/en/authentication/connecting-to-github-with-ssh) or push over HTTPS using a personal access token — GitHub prompts you the first time.

**Zenodo doesn't see the release.**
The switch must be flipped *before* the release is created. Delete the release on GitHub, flip the switch on Zenodo, then re-publish the release.

**I need to keep the repo private until acceptance.**
GitHub allows private repos at no cost. The reviewers will still need a way to access it — the easiest is to add the Editor as a collaborator, or make the repository temporarily public during the review window. Zenodo requires a public GitHub release, so if you want the DOI before acceptance you need public visibility at least briefly.
