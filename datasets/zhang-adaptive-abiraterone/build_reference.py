#!/usr/bin/env python3
"""Build reference.json and SOURCES.json for the model `zhang-adaptive-abiraterone`.

Every number in reference.json is either parsed here from a vendored, checksummed file
(the two CC BY PMC XML files, the CC0 deposited data, the MIT KMPlotTrial.m) or typed from
a line of the vendored text in the Delphi worktree, with that line number beside it.
Nothing is computed from a simulation here. Run once after the pre-registration commit
(Delphi worktree, eeabf47fc); rerun only if a vendored file changes.

    python datasets/zhang-adaptive-abiraterone/build_reference.py
"""
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
T17 = "claim-sources/cancer-cell-cooperation/inputs/text/therapy-2017-abiraterone-first-report.txt"
T22 = "claim-sources/cancer-cell-cooperation/inputs/text/therapy-2022-abiraterone-pilot.txt"
C = "cancer-therapy-"
R17 = "https://raw.githubusercontent.com/cunninghamjj/Integrating-evolutionary-dynamics-into-treatment-of-mCRPC/c40d71fc0ac3dd73df2ec9e42278d81403e5ac06/"
R22 = "https://raw.githubusercontent.com/cunninghamjj/Evolution-based-mathematical-models-significantly-prolong-response-to-Abiraterone-in-mCRPC/ffa835ce8f4252d92a8c97f0e7324a1b6f87727b/"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(xml, table_id):
    root = ET.parse(HERE / "sources" / xml).getroot()
    for tw in root.iter("table-wrap"):
        if tw.get("id") == table_id:
            return [[" ".join("".join(c.itertext()).split()) for c in tr] for tr in tw.iter("tr")]
    raise SystemExit(f"table {table_id} not found in {xml}")


def num(s):
    return float(s.replace(",", "").replace("%", "").replace("<", "").strip())


# ---- 2017 paper, Table 1 (the authors' simulated values), Table 2 (measured), Table 3 ----
t1 = rows("PMC5703947.xml", "Tab1")
table1, patient = {}, None
for r in t1[1:]:
    if len(r) == 1:
        patient = "patient1" if "#1" in r[0] else "patient2"
        table1[patient] = {}
    else:
        table1[patient][r[0]] = {
            "t5": num(r[1]),
            "t90": None if r[2].startswith("Indef") else num(r[2]),
            "t90_text": r[2],
            "dose_pct": num(r[3]),
            "dose_text": r[3],
        }
t2 = rows("PMC5703947.xml", "Tab2")
table2 = {r[0]: num(r[4]) for r in t2[1:] if len(r) == 5}
table2_average = num([r for r in t2 if r[0].startswith("Average")][0][1])
t3 = rows("PMC5703947.xml", "Tab3")
m1 = [[float(v) for v in r[1:4]] for r in t3[2:5]]
m2 = [[float(v) for v in r[5:8]] for r in t3[2:5]]

# ---- 2022 paper, Appendix 2 tables 3 and 4, Appendix 1 table 1 ----
a3 = {r[0]: {"xS0": num(r[1]), "xR0": num(r[2]), "alpha_RS": num(r[3]), "beta_SC": num(r[4])}
      for r in rows("PMC9239688.xml", "app2table3")[1:]}
a4 = {r[0]: {"xS_tABI": num(r[1]), "xR_tABI": num(r[2]), "xR_over_xS_pct": num(r[3]), "ttp_months": num(r[4])}
      for r in rows("PMC9239688.xml", "app2table4")[1:]}

# ---- KMPlotTrial.m (MIT): per-patient time to progression and censoring flag ----
km_src = (HERE / "deposited" / "KMPlotTrial.m").read_text()


def km_block(name):
    m = re.search(name + r"\s*=\s*\[(.*?)\];", km_src, re.S)
    out = []
    for a, b in re.findall(r"([0-9.]+)\s*,\s*([01])\s*;", m.group(1) + ";"):
        out.append([float(a), int(b)])
    return out


km = {"control": km_block("control"), "adaptive": km_block("adaptive")}

reference = {
    "model": "zhang-adaptive-abiraterone",
    "built_by": "datasets/zhang-adaptive-abiraterone/build_reference.py",
    "kinds": "measured = observed in patients and reported by the paper; simulated-by-authors = output of the authors' model as printed in their paper; assumed-by-authors / fitted-by-authors = parameter values of the papers; none of the numbers below was computed by the model built here",
    "clinical_2022": {
        "median_ttp_adaptive_months": {"value": 33.5, "unit": "months", "n": 17, "source": f"{T22} lines 19 and 74", "claim": C + "2022-abiraterone-pilot-08", "kind": "measured (Kaplan-Meier median as reported; non-randomized comparison)"},
        "median_ttp_soc_months": {"value": 14.3, "unit": "months", "n": 16, "source": f"{T22} lines 19 and 74", "claim": C + "2022-abiraterone-pilot-08", "kind": "measured (as reported; comparison group from chart review)"},
        "ttp_ratio": {"value": round(33.5 / 14.3, 4), "unit": "ratio", "source": "33.5 / 14.3 from the two medians above", "kind": "derived from measured"},
        "fraction_time_off_drug_A": {"value": 0.46, "unit": "fraction of time on trial", "n": 17, "source": f"{T22} line 19 (abstract) and line 75", "claim": C + "2022-abiraterone-pilot-11", "kind": "measured, as reported"},
        "fraction_time_off_drug_B": {"value": 0.54, "unit": "fraction of time on trial", "n": 17, "source": f"{T22} line 102", "claim": C + "2022-abiraterone-pilot-11", "kind": "measured, as reported; contradicts lines 19 and 75 of the same text; neither value is chosen here"},
        "four_on_study_range_months": {"value": [52, 69], "unit": "months", "n": 4, "source": "PMC9239688 XML, Figure 1 caption (the body text gives 53-70)", "claim": C + "2022-abiraterone-pilot-10", "kind": "measured"},
    },
    "clinical_2017": {
        "cumulative_dose_fraction": {"value": table2_average / 100, "unit": "fraction of standard dosing", "n": len(table2), "source": f"PMC5703947 XML Tab2, last row; {T17} lines 9 and 40", "claim": C + "2017-abiraterone-first-report-06", "kind": "measured (interim)"},
        "dose_pct_per_patient": {"value": table2, "unit": "% of standard dose", "n": len(table2), "source": "PMC5703947 XML Tab2", "kind": "measured (interim)"},
        "cycle_length_range": {"value": "3 months to more than 1 year", "lower_bound_days": 91, "unit": "days (lower bound = 3 months, rounded down from 3 x 30.4375)", "source": f"{T17} line 39", "kind": "measured (interim, range only)"},
    },
    "model_2017": {
        "table1": {"value": table1, "unit": "simulation steps; % of continuous dose", "source": "PMC5703947 XML table-wrap Tab1", "kind": "simulated-by-authors"},
        "table3_patient1": {"value": m1, "unit": "dimensionless; rows = affected type, columns = acting type, order T+, TP, T-", "source": "PMC5703947 XML table-wrap Tab3", "claim": C + "2017-abiraterone-first-report-05", "kind": "assumed-by-authors"},
        "table3_patient2": {"value": m2, "unit": "dimensionless", "source": "PMC5703947 XML table-wrap Tab3", "kind": "assumed-by-authors"},
        "orderings": {"value": 22, "classes": {"no_Tminus": 12, "low_Tminus": 4, "Tminus_at_least_20pct": 6}, "unit": "count of rank orderings", "source": f"{T17} lines 71-74", "kind": "stated by the paper (a count over its own model)"},
        "growth_rates_per_day": {"value": [0.278, 0.355, 0.665], "unit": "per day, before the paper's scaling 'to 10%'", "source": f"PMC5703947 XML inline-formula IEq1; {T17} line 66", "kind": "assumed-by-authors (cell-line doubling times)"},
    },
    "model_2022": {
        "r_S": {"value": 0.0156, "unit": "per day", "source": f"{T22} line 92", "claim": C + "2022-abiraterone-pilot-15", "kind": "estimated-by-authors from PSA"},
        "r_R": {"value": 0.0091, "unit": "per day", "source": f"{T22} line 92", "claim": C + "2022-abiraterone-pilot-15", "kind": "estimated-by-authors from PSA"},
        "alpha_RS": {"value": 6, "unit": "dimensionless", "source": f"{T22} line 93; PMC9239688 XML Appendix 2", "claim": C + "2022-abiraterone-pilot-16", "kind": "fitted-by-authors"},
        "beta_SC": {"value": 8, "unit": "dimensionless", "source": "PMC9239688 XML Appendix 2", "kind": "fitted-by-authors"},
        "appendix2_table3": {"value": a3, "unit": "cells, model units", "n": len(a3), "source": "PMC9239688 XML table-wrap app2table3", "kind": "fitted-by-authors"},
        "appendix2_table4": {"value": a4, "unit": "cells (model units); %; months", "n": len(a4), "source": "PMC9239688 XML table-wrap app2table4", "kind": "fitted-by-authors (populations); measured (ttp_months, clinical time to progression; no censoring flag in the table)"},
        "km_plot_trial": {"value": km, "unit": "[months, flag]; in the authors' kmplot convention the flag 1 marks a censored time", "n": {k: len(v) for k, v in km.items()}, "source": "deposited/KMPlotTrial.m (MIT), arrays `control` and `adaptive`; values are in the file's order, not labelled by patient", "kind": "measured"},
        "statement_line_93": {"value": "after 3-4 consecutive optimal cycles the resistant population approaches extinction with a ratio of 6; not with the pre-trial ratio of about 2", "source": f"{T22} line 93", "claim": C + "2022-abiraterone-pilot-17", "kind": "simulated-by-authors (statement)"},
        "statement_line_103": {"value": "every standard-of-care patient would have benefited from adaptive dosing", "source": f"{T22} line 103", "claim": C + "2022-abiraterone-pilot-20", "kind": "simulated-by-authors (statement)"},
    },
}
(HERE / "reference.json").write_text(json.dumps(reference, indent=1, ensure_ascii=False) + "\n")


def entry(path, url, retrieved, licence, note):
    p = HERE / path
    return {"file": path, "url": url, "retrieved": retrieved, "bytes": p.stat().st_size, "sha256": sha(p), "licence": licence, "stored": True, "note": note}


def remote(url, retrieved, nbytes, sha256, licence, note):
    return {"file": None, "url": url, "retrieved": retrieved, "bytes": nbytes, "sha256": sha256, "licence": licence, "stored": False, "note": note}


code = json.loads((HERE / "code-checksums.json").read_text()) if (HERE / "code-checksums.json").exists() else []
sources = {
    "model": "zhang-adaptive-abiraterone",
    "log": "every request below is a row of claim-sources/cancer-cell-cooperation/searches/model-zhang-adaptive-abiraterone.jsonl in the Delphi worktree",
    "files": [
        entry("sources/PMC5703947.xml", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=5703947&rettype=xml", "2026-12-05T14:43:39Z", "CC BY 4.0", "Zhang, Cunningham, Brown, Gatenby 2017, Nat Commun 8:1816, doi:10.1038/s41467-017-01968-5. Eq. 1, Eq. 2, growth rates, Tables 1-3."),
        entry("sources/PMC9239688.xml", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=9239688&rettype=xml", "2026-12-05T14:44:27Z", "CC BY 4.0", "Zhang, Cunningham, Brown, Gatenby 2022, eLife 11:e76284, doi:10.7554/eLife.76284. Eqs. 2-3, Appendix 2 tables 3 and 4, data-availability statement."),
        entry("deposited/TrialPatientData.mat", R22 + "data/TrialPatientData.mat", "2026-12-05T14:56:22Z", "CC0 1.0 (data/LICENSE of the repository)", "Per patient: day, PSA (ng/ml), abiraterone flag, PSA divided by its maximum. Downloaded after the pre-registration commit."),
        entry("deposited/TrialPatientData.xlsx", R22 + "data/TrialPatientData.xlsx", "2026-12-05T14:56:22Z", "CC0 1.0", "The same data as a spreadsheet. Stored and checksummed; not parsed (openpyxl is not installed in the project's environment)."),
        entry("deposited/optimizedModelFits.mat", R22 + "data/optimizedModelFits.mat", "2026-12-05T14:56:22Z", "CC0 1.0", "32 rows [xS(0), xR(0), alpha_RS, beta_SC] in the order P1001..P1020, C001..C015 (order from code/GiveAlternativeTreatments.m)."),
        entry("deposited/LICENSE-CC0.txt", R22 + "data/LICENSE", "2026-12-05T14:56:22Z", "CC0 1.0", "Licence text of the deposited data folder."),
        entry("deposited/KMPlotTrial.m", R22 + "code/KMPlotTrial.m", "2026-12-05T15:59:56Z", "MIT (code/LICENSE, copyright 2022 Jessica Cunningham)", "Per-patient times to progression with censoring flags, as plotted in the paper's Figure 1. First read after the pre-registration commit."),
        entry("deposited/LICENSE-MIT-code.txt", R22 + "code/LICENSE", "2026-12-05T15:59:56Z", "MIT", "Licence text of the code folder; kept beside KMPlotTrial.m as the licence requires."),
    ],
    "read_not_stored": [
        remote("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=8967123&rettype=xml", "2026-12-05T14:49:06Z", 148660, "7db3c49e706d5f80692d88aed28e059752193cb9a8e1142513ff3c8c5ba9d047", "no reuse licence (author manuscript in PMC)", "Viossat & Noble 2021, Nat Ecol Evol, doi:10.1038/s41559-021-01428-w (PMC8967123). Read for the conditions under which containment delays progression; restated in model.md, not copied."),
        remote("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=8455086&rettype=xml", "2026-12-05T14:49:18Z", 142784, "c2f54abca53fa21c1360def2ad79376d52c07d92af9219823cfc6c563ad8793e", "no reuse licence (author manuscript in PMC)", "Strobl et al. 2021, Cancer Res, doi:10.1158/0008-5472.CAN-20-0806 (PMC8455086). Read for the role of turnover and cost; restated, not copied."),
    ] + [remote(c["url"], c["retrieved"], c["bytes"], c["sha256"],
                "no licence (all rights reserved by default)" if "Integrating-evolutionary" in c["url"] else "MIT",
                "Authors' program for the 2017 paper, commit c40d71f: read for the simulation settings, restated in model.md and re-implemented from the paper's equations; no line copied, the hard-coded equilibrium values in it are not used." if "Integrating-evolutionary" in c["url"] else "Authors' program for the 2022 paper, commit ffa835c (Software Heritage swh:1:rev:ffa835ce8f4252d92a8c97f0e7324a1b6f87727b): read for the integration scheme and the rule; re-implemented, not copied.")
           for c in code if not c["url"].endswith("code/KMPlotTrial.m") and not c["url"].endswith("code/LICENSE")],
    "not_fetched": [
        {"what": "Supplementary Information of the 2017 paper (41467_2017_1968_MOESM1_ESM.pdf, Supplementary Tables 1-3)", "why": "not needed for any pre-registered criterion: the equations, parameters and Tables 1-3 are in the article XML"},
    ],
}
(HERE / "SOURCES.json").write_text(json.dumps(sources, indent=1, ensure_ascii=False) + "\n")
print("reference.json sha256", sha(HERE / "reference.json"))
print("SOURCES.json files:", len(sources["files"]), "read_not_stored:", len(sources["read_not_stored"]))
for f in sources["files"]:
    print(f["sha256"], f["bytes"], f["file"])
