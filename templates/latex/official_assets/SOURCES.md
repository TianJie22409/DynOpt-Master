# Official Publisher LaTeX Assets Provenance

All 14 submission venues in DynOpt-Master (`PaperWriter`) use genuine official publisher/conference `.cls` / `.sty` / `.bst` packages.

## A. Bundled Official Assets (`templates/latex/official_assets/`)

The following 7 official packages are not bundled in TeX Live 2026 by default and are vendored directly from official publisher releases so `create_modular_latex_project` automatically copies them into each initialized manuscript directory:

1. `springer_nature/` (used by `springer_nature` and `nature`)
   - Official package: Springer Nature LaTeX Template v3.1 (December 2024)
   - Official source: `https://www.springernature.com/gp/authors/campaigns/latex-author-support` (`https://cms-resources.apps.public.k8s.springernature.io/springer-cms/rest/v1/content/18782940/data/v12`)
   - Files: `sn-jnl.cls`, `sn-mathphys-num.bst`, `sn-nature.bst`, `sn-basic.bst`, `sn-aps.bst`, `sn-vancouver-num.bst`

2. `mdpi/` (used by `mdpi`)
   - Official package: MDPI Official LaTeX Template (ACS 2027 release)
   - Official source: `https://www.mdpi.com/authors/latex` (`https://res.mdpi.com/data/MDPI_template_ACS.zip`)
   - Files: `Definitions/mdpi.cls`, `Definitions/mdpi.bst`, `Definitions/journalnames.tex`, `Definitions/unicode.tex`, `Definitions/mdpi_apacite.bst`, `Definitions/mdpi_apacite.sty`, `Definitions/mdpi_chicago.bst`, `Definitions/logo-orcid.pdf`, `Definitions/logo-mdpi.eps`, `Definitions/logo-updates.eps`, plus TeX Live `epstopdf` pre-converted `logo-mdpi-eps-converted-to.pdf`, `logo-updates.pdf`, `logo-updates-eps-converted-to.pdf` for `-no-shell-escape` compatibility.

3. `siam/` (used by `siam`)
   - Official package: SIAM Journal Article Class (`siamart.cls` + `siamplain.bst`)
   - Official source: SIAM Author Macros (`https://www.siam.org/publications/journals/information-for-authors/latex-macros`, mirror `https://github.com/tgkolda/siam-latex`)
   - Files: `siamart.cls`, `siamplain.bst`

4. `aiaa/` (used by `aiaa`, e.g., AIAA JGCD / AIAA Journal / AIAA SciTech)
   - Official package: AIAA Official LaTeX Class v1.2 (`new-aiaa.cls` + `new-aiaa.bst`, developed with Overleaf for AIAA Journals and Technical Conferences)
   - Official source: `https://www.aiaa.org/publications/journals/Journal-Author` (mirror `https://github.com/zbeekman/AIAA-Conf-Template`)
   - Files: `new-aiaa.cls`, `new-aiaa.bst`

5. `neurips/` (used by `neurips`)
   - Official package: NeurIPS 2025 Official LaTeX Style (`neurips_2025.sty`)
   - Official source: `https://neurips.cc/Conferences/2025/PaperInformation/StyleFiles` (`https://media.neurips.cc/Conferences/NeurIPS2025/Styles.zip`)
   - Files: `neurips_2025.sty`

6. `jmlr/` (used by `jmlr`)
   - Official package: Journal of Machine Learning Research Official Style (`jmlr2e.sty`)
   - Official source: `https://www.jmlr.org/format/format.html` (`https://github.com/JmlrOrg/jmlr-style-file`)
   - Files: `jmlr2e.sty`

7. `arxiv/` (used by `arxiv`)
   - Official package: Standard arXiv Preprint Style (`arxiv.sty`)
   - Official source: `https://github.com/kourgeorge/arxiv-style`
   - Files: `arxiv.sty`

## B. Native TeX Live 2026 Official Publisher Classes

The remaining 6 venues directly invoke genuine official publisher classes installed in TeX Live 2026 (`D:\texlive\2026\texmf-dist`):

- `elsevier`: `elsarticle.cls` + `elsarticle-num.bst`
- `ieee_journal`: `IEEEtran.cls [journal]` + `IEEEtran.bst`
- `conference`: `IEEEtran.cls [conference]` + `IEEEtran.bst`
- `springer_lncs`: `llncs.cls [runningheads]` + `splncs04.bst`
- `acm`: `acmart.cls [sigconf,nonacm]` + `ACM-Reference-Format.bst`
- `aps_revtex`: `revtex4-2.cls [aps,pre,reprint]` + `apsrev4-2.bst`
