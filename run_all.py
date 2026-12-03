#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_all.py — one-file reproduction package for the reviewer-response analyses
===============================================================================

Companion data file : osf_master_data.csv  (place next to this script)
Outputs             : ./osf_results/  (all tables, logs, and a verification summary)

WHAT THIS SCRIPT REPRODUCES
---------------------------
The eight reviewer comments addressed in the revision (all numbers reported
in the response letter and the revised manuscript / SI appendix):

  Comment 1 & 7   R coxph joint country Wald tests for S1-S6, S5b, S5c,
                  FA-S5, FA-S6 (Table 2 S6 column, Tables S7, S8, S10).
  Comment 2       the 30-year upper bound: 67 over-30y retraction records,
                  56 OpenAlex-matched, cap-relaxed re-estimation of
                  S1/S4/S5/S6 on the augmented sample (Table S8 new rows).
  Comment 3       citation-window definition: share of retraction-year
                  citations in the post count; strict-split sensitivity
                  (post = year > retraction_year).
  Comment 4       cox.zph proportional-hazards tests (global and per
                  covariate) for S4, S5, S6, FA-S6.
  Comment 5       zero-length interval audit (1,792 intervals) and width
                  sensitivity (0.5, 1 month, 1 day).
  Comment 6       NB2 vs NB1 dispersion: corrected moment estimator
                  alpha = sum((y-mu)^2 - y) / sum(mu^2); full corrected
                  NB1-NB4 tables (Table S5) and country-specific slopes
                  (Table S9).
  Comment 8       Python sandwich implementation of the S6 / FA-S6 joint
                  tests (16.6 / 17.8) vs the R validation standard
                  (18.7 / 24.7).
  Disclosure      the deduplication check (one record per DOI) with the
                  corrected cluster-robust covariance (joint = 66.2).

REQUIREMENTS
------------
  Python >= 3.10 : pandas, numpy, statsmodels, scipy  (mandatory)
                   lifelines  (optional; only for the Comment 8 Python
                   sandwich reproduction — skipped with a warning if absent)
  R >= 4.0 with the `survival` package (Rscript on PATH)

USAGE
-----
  python run_all.py                 # reproduce everything from osf_master_data.csv
  python run_all.py --build-master  # AUTHORS ONLY: rebuild osf_master_data.csv
                                     # from the raw sources (Retraction Watch
                                     # database + OpenAlex snapshot; not
                                     # redistributed on OSF)

RUNTIME: ~10-30 minutes depending on hardware (the time-varying Cox fits in
the width sensitivity are the slowest part).
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as scs

HERE = Path(__file__).resolve().parent
MASTER = HERE / "osf_master_data.csv"
WORK = HERE / "osf_results"

T0 = time.time()


def log(msg):
    print("[%6.1fs] %s" % (time.time() - T0, msg), flush=True)


# =============================================================================
# Expected values (paper / revised manuscript) for the automatic verification
# =============================================================================
EXPECTED = [
    # (label, expected, tolerance)
    ("design rows (in-sample N)",              60084,    0),
    ("TV interval rows",                       181440,   0),
    ("zero-length TV intervals",               1792,     0),
    ("S4 joint country Wald (R)",              110.29,   0.5),
    ("S5 joint country Wald (R)",              137.63,   0.5),
    ("S6 joint country Wald (R)",              18.71,    0.5),
    ("S5b joint country Wald (R)",             171.38,   0.5),
    ("S5c joint country Wald (R)",             49.78,    0.5),
    ("FA-S5 joint country Wald (R)",           148.59,   0.5),
    ("FA-S6 joint country Wald (R)",           24.70,    0.5),
    ("S6 China HR (R, Table 2)",               1.134,    0.01),
    ("S6 China CI lo (R, Table 2)",            0.936,    0.01),
    ("S6 China CI hi (R, Table 2)",            1.374,    0.01),
    ("S5 China HR (R)",                        1.023,    0.01),
    ("S1 joint country Wald (R)",              247.41,   0.5),
    ("zph GLOBAL S4",                          35055.9,  5.0),
    ("zph GLOBAL S5",                          27662.4,  5.0),
    ("zph GLOBAL S6",                          4641.7,   2.0),
    ("zph GLOBAL FA-S6",                       4625.2,   2.0),
    ("TV width 0.5y: tv_log_vis HR",           1.0012,   0.0005),
    ("TV width 0.5y: country joint",           91.76,    0.5),
    ("TV width 1mo: tv_log_vis HR",            1.0016,   0.0005),
    ("TV width 1mo: country joint",            95.06,    0.5),
    ("TV width 1d: tv_log_vis HR",             1.0017,   0.0005),
    ("TV width 1d: country joint",             92.20,    0.5),
    (">30y retraction records",                67,       0),
    ("OpenAlex-matched >30y records",          56,       0),
    ("augmented design rows (cap-relaxed)",    60140,    0),
    ("hb subsample (cap-relaxed)",             42260,    0),
    # Corrected augmented design: the 56 extras carry their true country
    # codes and the Subject_Social_Humanities dummy is retained for the
    # full augmented sample (the first audit build zeroed it and forced
    # all extras to cty_Unknown; values below are from the corrected build).
    ("cap-relaxed S1 joint",                   222.27,   0.5),
    ("cap-relaxed S4 joint",                   103.14,   0.5),
    ("cap-relaxed S5 joint",                   135.06,   0.5),
    ("cap-relaxed S6 joint",                   17.56,    0.5),
    ("cap-relaxed S5 China HR",                1.012,    0.01),
    ("NB1 corrected alpha",                    5.776,    0.02),
    ("NB2 corrected alpha",                    6.471,    0.02),
    ("NB3 corrected alpha",                    2.661,    0.02),
    ("NB4 corrected alpha",                    2.666,    0.02),
    ("NB4 joint interaction Wald",             65.5,     0.5),
    ("NB4 US base slope IRR",                  0.971,    0.005),
    ("NB4 UK slope IRR",                       1.078,    0.005),
    ("strict-split NB3 latency IRR",           0.975,    0.005),
    ("retraction-year citation share (median)", 0.500,   0.005),
    ("dedup N",                                59923,    0),
    ("dedup NB4 alpha",                        2.665,    0.02),
    ("dedup NB4 joint Wald",                   66.2,     0.5),
    ("dedup US base slope IRR",                0.968,    0.005),
    ("dedup UK slope IRR",                     1.076,    0.005),
    ("Python S6 joint (lifelines sandwich)",   16.6,     0.3),
    ("Python FA-S6 joint (lifelines sandwich)", 17.8,    0.3),
    # ---- paper-reported values: Table 1 / S1 descriptives -----------------
    ("Table 1: China N",                       33564,    0),
    ("Table 1: Japan N",                       1303,     0),
    ("Table 1: China median latency",          1.23,     0.005),
    ("Table 1: Japan median latency",          4.60,     0.01),
    ("Table 1: US median latency",             2.28,     0.005),
    ("Table 1: sample median latency",         1.37,     0.005),
    ("Latency mean",                           2.45,     0.005),
    ("Latency 90th percentile",                6.17,     0.01),
    ("Post citations median",                  2.0,      0),
    ("Post citations mean",                    7.8,      0.05),
    ("Post citations zero share (%)",          24.7,     0.1),
    ("Table 1: China paper mill (%)",          29.6,     0.1),
    ("Table 1: China fake peer review (%)",    47.3,     0.1),
    ("Batch cells (>=200)",                    68,       0),
    ("Batch papers",                           45862,    0),
    ("Batch share (%)",                        76.3,     0.1),
    # ---- Table 2 / S7 / S10 coefficients (R coxph) -------------------------
    ("Table 2: S2 China HR",                   1.30,     0.005),
    ("Table 2: S3 China HR",                   1.50,     0.005),
    ("Table 2: S4 China HR",                   1.34,     0.005),
    ("Table 2: S1 China HR",                   2.01,     0.005),
    ("Table 2: S1 Japan HR",                   0.68,     0.005),
    ("Table 2: S2 Japan HR",                   0.75,     0.005),
    ("Concordance S1",                         0.57,     0.005),
    ("Concordance S5",                         0.77,     0.005),
    ("Table S7: S4b China HR",                 1.51,     0.005),
    ("Table S7: S5b China HR",                 1.16,     0.005),
    ("Table S7: S4b joint country Wald",       123.6,    0.5),
    ("Table S10: FA-S1 China HR",              1.90,     0.01),
    ("Table S10: FA-S1 joint",                 219.4,    0.5),
    # ---- Table S2 robustness variants (R coxph) ---------------------------
    ("Table S2: V1 joint",                     21.1,     0.5),
    ("Table S2: V1 China HR",                  0.92,     0.005),
    ("Table S2: V1b joint",                    53.4,     0.5),
    ("Table S2: V1b China HR",                 0.90,     0.005),
    ("Table S2: V2 joint",                     139.9,    0.5),
    ("Table S2: V2 Japan HR",                  0.62,     0.005),
    ("Table S2: V3 joint",                     141.0,    0.5),
    ("Table S2: V3 China HR",                  1.60,     0.005),
    ("Table S2: V3 N",                         22902,    0),
    ("Table S2: V4 joint",                     153.5,    0.5),
    ("Table S2: V4 N",                         42343,    0),
    ("Table S2: V5 joint",                     29.4,     0.5),
    ("Table S2: V5 China-any HR",              1.19,     0.005),
    ("Table S2: V5 N",                         10136,    0),
    ("Table S2: V5b China-any HR",             1.08,     0.005),
    # ---- Table S3 early visibility (R coxph) ------------------------------
    ("Table S3: EV1 HR",                       0.83,     0.005),
    ("Table S3: EV1 CI lo",                    0.76,     0.005),
    ("Table S3: EV1 CI hi",                    0.92,     0.005),
    ("Table S3: EV2 HR",                       0.99,     0.005),
    ("Table S3: EV2 N",                        21185,    0),
    ("Table S3: EV3 HR",                       0.92,     0.005),
    ("Table S3: EV4 HR",                       0.49,     0.006),
    ("Table S3: EV5 joint interaction",        9.3,      0.3),
    # ---- Table S4 time-varying Cox (R coxph) ------------------------------
    ("Table S4: TV1 HR",                       1.001,    0.0006),
    ("Table S4: TV1 CI lo",                    0.943,    0.002),
    ("Table S4: TV1 CI hi",                    1.063,    0.002),
    ("Table S4: TV1 joint country",            91.8,     0.5),
    ("Table S4: TV1 concordance",              0.631,    0.005),
    ("Table S4: TV2 Japan x tv HR",            1.157,    0.005),
    ("Table S4: TV2 Unknown x tv HR",          1.595,    0.005),
    ("Table S4: TV2 joint interaction",        50.2,     0.5),
    ("Table S4: TV4 static rate HR",           0.481,    0.005),
    # ---- Table S11 duplicate-DOI Cox models (R coxph, the designated
    # validation standard; the printed lifelines audit values were
    # 256.3 / 152.6 / 129.0 / 16.9 (P 0.051), updated in the revision) ----
    ("Table S11: D1 joint",                    256.02,   0.5),
    ("Table S11: D2 joint",                    152.41,   0.5),
    ("Table S11: D5 joint",                    128.69,   0.5),
    ("Table S11: D6 joint",                    18.67,    0.5),
    ("Table S11: D5c joint (DOI clustered)",   312.3,    1.0),
    ("Table S11: D5c China HR",                1.02,     0.01),
]

ACTUAL = {}


def check(label, value, note=""):
    ACTUAL[label] = value
    exp, tol = None, None
    for lab, e, t in EXPECTED:
        if lab == label:
            exp, tol = e, t
            break
    if exp is None:
        print("  [new ] %-42s %s" % (label, value), flush=True)
        return
    okk = abs(float(value) - float(exp)) <= tol
    print("  [%s] %-42s actual=%-14s expected=%-10s tol=%s %s"
          % ("PASS" if okk else "FAIL", label, value, exp, tol, note), flush=True)


# =============================================================================
# Shared variable construction (identical to the canonical pipeline script)
# =============================================================================
COUNTRY_CATS = ["China", "United States", "India", "Iran", "Japan",
                "South Korea", "United Kingdom", "Germany", "Other", "Unknown"]
REASONS = ["Paper_Mill", "Image_Issue", "Misconduct_Data", "Plagiarism",
           "Fake_Peer_Review", "Honest_Error"]

GAZETTEER = {
    "China": ["china", "peoples republic of china", "pr china", "p r china",
              "p.r. china", "prc", "p.r.c", "cn"],
    "United States": ["united states", "usa", "u.s.a.", "u s a",
                      "united states of america"],
    "India": ["india"],
    "Iran": ["iran", "islamic republic of iran"],
    "Japan": ["japan"],
    "South Korea": ["south korea", "republic of korea", "s. korea",
                    "korea republic"],
    "United Kingdom": ["united kingdom", "uk", "u.k.", "england", "scotland",
                       "wales", "northern ireland", "great britain"],
    "Germany": ["germany", "deutschland"],
    "Egypt": ["egypt"], "Australia": ["australia"], "Canada": ["canada"],
    "Russia": ["russia", "russian federation"], "Italy": ["italy", "italia"],
    "France": ["france"], "Pakistan": ["pakistan"],
    "Brazil": ["brazil", "brasil"], "Turkey": ["turkey", "turkiye"],
    "Saudi Arabia": ["saudi arabia", "kingdom of saudi arabia", "ksa"],
    "Netherlands": ["netherlands", "the netherlands"], "Spain": ["spain"],
    "Switzerland": ["switzerland"], "Sweden": ["sweden"], "Poland": ["poland"],
    "Malaysia": ["malaysia"], "Nigeria": ["nigeria"], "Mexico": ["mexico"],
    "Taiwan": ["taiwan"], "Thailand": ["thailand"],
    "Vietnam": ["vietnam", "viet nam"], "Iraq": ["iraq"],
    "Ethiopia": ["ethiopia"], "South Africa": ["south africa"],
    "Denmark": ["denmark"], "Finland": ["finland"], "Norway": ["norway"],
    "Austria": ["austria"], "Belgium": ["belgium"], "Greece": ["greece"],
    "Portugal": ["portugal"], "Czech Republic": ["czech republic", "czechia"],
    "Ukraine": ["ukraine"], "Romania": ["romania"], "Hungary": ["hungary"],
    "Israel": ["israel"], "Singapore": ["singapore"],
    "New Zealand": ["new zealand"], "Chile": ["chile"],
    "Argentina": ["argentina"], "Colombia": ["colombia"],
    "Indonesia": ["indonesia"], "Philippines": ["philippines"],
    "Bangladesh": ["bangladesh"], "Sri Lanka": ["sri lanka"],
    "Jordan": ["jordan"], "United Arab Emirates": ["united arab emirates",
                                                    "uae"],
    "Qatar": ["qatar"], "Kuwait": ["kuwait"], "Oman": ["oman"],
    "Lebanon": ["lebanon"], "Morocco": ["morocco"], "Tunisia": ["tunisia"],
    "Algeria": ["algeria"], "Kenya": ["kenya"], "Ghana": ["ghana"],
    "Cameroon": ["cameroon"], "Uganda": ["uganda"], "Tanzania": ["tanzania"],
    "Croatia": ["croatia"], "Serbia": ["serbia"], "Bulgaria": ["bulgaria"],
    "Slovakia": ["slovakia"], "Slovenia": ["slovenia"],
    "Lithuania": ["lithuania"], "Latvia": ["latvia"], "Estonia": ["estonia"],
    "Ireland": ["ireland"], "Iceland": ["iceland"],
    "Luxembourg": ["luxembourg"], "Cyprus": ["cyprus"],
    "Belarus": ["belarus"], "Kazakhstan": ["kazakhstan"],
    "Uzbekistan": ["uzbekistan"], "Azerbaijan": ["azerbaijan"],
    "Armenia": ["armenia"], "Mongolia": ["mongolia"], "Nepal": ["nepal"],
    "Myanmar": ["myanmar", "burma"], "Cambodia": ["cambodia"],
    "Brunei": ["brunei"], "Hong Kong": ["hong kong", "hongkong"],
    "Venezuela": ["venezuela"], "Peru": ["peru"], "Ecuador": ["ecuador"],
    "Uruguay": ["uruguay"], "Paraguay": ["paraguay"], "Bolivia": ["bolivia"],
    "Cuba": ["cuba"], "Jamaica": ["jamaica"],
    "Zimbabwe": ["zimbabwe"], "Zambia": ["zambia"], "Botswana": ["botswana"],
    "Namibia": ["namibia"], "Senegal": ["senegal"], "Sudan": ["sudan"],
    "Libya": ["libya"], "Syria": ["syria"], "Yemen": ["yemen"],
    "Afghanistan": ["afghanistan"], "Kyrgyzstan": ["kyrgyzstan"],
    "Tajikistan": ["tajikistan"], "Moldova": ["moldova"],
    "Bosnia": ["bosnia and herzegovina", "bosnia"],
    "North Macedonia": ["north macedonia", "macedonia"],
    "Albania": ["albania"], "Montenegro": ["montenegro"], "Kosovo": ["kosovo"],
}
_GAZ_PATTERNS = []
for _canon, _variants in GAZETTEER.items():
    for _v in _variants:
        _GAZ_PATTERNS.append(
            (re.compile(r"(?:^|[,\s])" + re.escape(_v) + r"\.?\s*$",
                        re.I), _canon))
_DIACRITICS = str.maketrans({"ü": "u", "ö": "o", "é": "e", "è": "e",
                             "á": "a", "à": "a", "â": "a", "ã": "a",
                             "ç": "c", "í": "i", "ó": "o", "ú": "u",
                             "ń": "n", "š": "s", "č": "c", "ř": "r",
                             "ł": "l"})


def parse_first_author_country(inst):
    """Country of the first-listed institutional string (first author's
    primary affiliation under the database's author-order convention)."""
    if not isinstance(inst, str) or not inst.strip():
        return None
    first = inst.split(";")[0].strip()
    low = first.lower().rstrip(".,;").translate(_DIACRITICS)
    if not low or low in ("unavailable", "not available", "n/a"):
        return None
    for pat, canon in _GAZ_PATTERNS:
        if pat.search(" " + low):
            return canon
    return None


def construct_core(df):
    """Canonical variable construction (identical to the pipeline script):
    country blocks, covariates, dummies. Operates in place, returns names."""
    craw = df["Country"].fillna("").astype(str)
    df["country_list"] = craw.apply(
        lambda s: [x.strip() for x in s.split(";") if x.strip()] if s else [])
    df["lead_country"] = df["country_list"].apply(
        lambda l: l[0] if l else "Unknown")
    df["n_countries"] = df["country_list"].apply(len)
    df["intl_collab"] = (df["n_countries"] >= 2).astype(int)
    df["china_any"] = df["country_list"].apply(lambda l: int("China" in l))
    df["country_cat"] = df["lead_country"].apply(
        lambda c: c if c in COUNTRY_CATS[:-2]
        else ("Unknown" if c == "Unknown" else "Other"))
    for c in COUNTRY_CATS:
        if c != "United States":
            df["cty_" + c.replace(" ", "_")] = (
                df["country_cat"] == c).astype(float)
    country_d = ["cty_" + c.replace(" ", "_") for c in COUNTRY_CATS
                 if c != "United States"]

    df["fa_country"] = df["Institution"].apply(parse_first_author_country)
    fa_cat = df["fa_country"].apply(
        lambda c: c if c in COUNTRY_CATS[:-2]
        else ("Unknown" if c is None else "Other"))
    df["fa_country_cat"] = fa_cat
    for c in COUNTRY_CATS:
        if c != "United States":
            df["fcty_" + c.replace(" ", "_")] = (
                df["fa_country_cat"] == c).astype(float)
    fcountry_d = ["fcty_" + c.replace(" ", "_") for c in COUNTRY_CATS
                  if c != "United States"]

    df["log_authors_c"] = (df["log_authors"].astype(float)
                           - df["log_authors"].astype(float).mean())
    pre_rate = df["pre_retraction_citations"] / df["latency_years"].clip(
        lower=0.25)
    lpc = np.log1p(pre_rate)
    wlo, whi = lpc.quantile([0.01, 0.99])
    df["log_pre_cite_rate"] = lpc.clip(wlo, whi)
    df["pub_decade_cat"] = df["pub_decade"].apply(
        lambda d: "pre1990" if d <= 1980 else str(int(d)))
    df["log_offset"] = np.log(df["exposure_years"] + 1 / 12)

    subject_d = pd.get_dummies(df["subject_group"], prefix="Subject").astype(float)
    subject_d = subject_d.drop(columns=["Subject_Life Sciences"])
    subject_d = subject_d.rename(columns=lambda c: c.replace(" & ", "_"))
    df[subject_d.columns] = subject_d
    subject_d_list = list(subject_d.columns)

    decade_d = pd.get_dummies(df["pub_decade_cat"], prefix="Decade").astype(float)
    decade_d = decade_d.drop(columns=["Decade_2000"])
    df[decade_d.columns] = decade_d
    decade_d_list = list(decade_d.columns)

    pubc_d = pd.get_dummies(df["Publisher_Cluster"], prefix="PubC").astype(float)
    pubc_d = pubc_d.drop(columns=[pubc_d.columns[0]])
    df[pubc_d.columns] = pubc_d
    pubc_d_list = list(pubc_d.columns)

    # batch retraction events (cluster-year and raw imprint-year calibers)
    cy = df.groupby(["Publisher_Cluster", "retraction_year"]).size().rename(
        "n").reset_index()
    batch_keys = set(map(tuple, cy.loc[cy["n"] >= 200,
                                       ["Publisher_Cluster",
                                        "retraction_year"]].values))
    df["batch_event"] = [int((c, y) in batch_keys) for c, y in
                         zip(df["Publisher_Cluster"], df["retraction_year"])]
    pyr_ = df.groupby(["Publisher", "retraction_year"]).size().rename(
        "n").reset_index()
    batch_keys_raw = set(map(tuple, pyr_.loc[pyr_["n"] >= 200,
                                             ["Publisher",
                                              "retraction_year"]].values))
    df["batch_event_raw"] = [int((c, y) in batch_keys_raw) for c, y in
                             zip(df["Publisher"], df["retraction_year"])]
    return dict(country_d=country_d, fcountry_d=fcountry_d,
                subject_d=subject_d_list, decade_d=decade_d_list,
                pubc_d=pubc_d_list, wlo=wlo, whi=whi)


# =============================================================================
# --build-master: rebuild osf_master_data.csv from the raw sources (authors)
# =============================================================================
RAW_ENRICHED = r"D:\Retraction Study\joi_study\data\analysis_sample_enriched.csv"
RAW_JSONL = r"D:\Retraction Study\joi_study\data\openalex_retracted.jsonl"
RAW_RW = r"D:\Retraction Study\retraction_watch.csv"


def norm_doi(d):
    d = (d or "").strip()
    if not d:
        return ""
    d = (d.replace("https://doi.org/", "").replace("http://doi.org/", "")
          .replace("doi.org/", ""))
    return d.replace("doi:", "").replace("DOI:", "").strip().lower()


def build_master():
    log("loading raw sources ...")
    en = pd.read_csv(RAW_ENRICHED, low_memory=False, encoding="utf-8-sig")
    log("enriched sample N=%d" % len(en))

    oa_by_id, oa_by_doi = {}, {}
    with open(RAW_JSONL, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            oa_by_id[rec.get("id")] = rec
            d = rec.get("doi")
            if d:
                oa_by_doi[str(d).lower().replace("https://doi.org/", "")] = rec
    log("OpenAlex records: %d" % len(oa_by_id))

    # ---- per-year citation counts as wide columns --------------------------
    def year_cols(recs_key_iter):
        rows = []
        for key in recs_key_iter:
            rec = key
            d = {}
            cby = rec.get("counts_by_year") or []
            if isinstance(cby, list):
                for item in cby:
                    if isinstance(item, dict) and item.get("year") is not None:
                        d["cite_y%d" % int(item["year"])] = \
                            item.get("cited_by_count", 0) or 0
            rows.append(d)
        return rows

    en_dicts = [oa_by_id.get(o) for o in en["oa_id"]]
    en_years = year_cols([r if r is not None else {} for r in en_dicts])
    ydf = pd.DataFrame(en_years, index=en.index)
    ydf = ydf.reindex(columns=sorted(ydf.columns)).fillna(0.0)
    # records without an OpenAlex entry: no citation-year data at all
    no_cby = [i for i, r in zip(en.index, en_dicts) if r is None]
    ydf.loc[no_cby, :] = np.nan
    en = pd.concat([en, ydf], axis=1)
    en["oa_cby"] = [int(r is not None) for r in en_dicts]
    en["over30y_excluded"] = 0

    # ---- 67 over-30y retraction records excluded by the tail-trim rule ----
    raw = pd.read_csv(RAW_RW, dtype=str)
    rd = pd.to_datetime(raw["RetractionDate"], format="%m/%d/%Y %H:%M",
                        errors="coerce")
    od = pd.to_datetime(raw["OriginalPaperDate"], format="%m/%d/%Y %H:%M",
                        errors="coerce")
    lat = (rd - od).dt.days / 365.25
    nat = raw["RetractionNature"].fillna("").str.strip().str.lower()
    m = rd.notna() & od.notna() & nat.eq("retraction") & (lat > 30)
    extra = raw[m].copy()
    log("over-30y formal retraction records: %d" % len(extra))

    top20 = set(en.loc[en["Publisher_Cluster"] != "Other_Publisher",
                       "Publisher"].dropna().unique())
    prefix_map = {"BLS": "Life Sciences", "HSC": "Health", "PHY": "Physical",
                  "ENV": "Physical", "B/T": "Social & Humanities",
                  "SOC": "Social & Humanities", "HUM": "Social & Humanities"}
    med_authors = en["author_count"].median()

    def subject_group(s):
        if pd.isna(s) or str(s).strip() == "":
            return "Multidisciplinary"
        first = str(s).split(";")[0].strip()
        if first.startswith("("):
            close = first.find(")")
            if close > 1:
                return prefix_map.get(first[1:close].strip().upper(),
                                      "Multidisciplinary")
        return "Multidisciplinary"

    def count_authors(s):
        if pd.isna(s) or str(s).strip() == "":
            return np.nan
        return len([a for a in str(s).split(";") if a.strip() != ""])

    rows, year_dicts = [], []
    for _, r in extra.iterrows():
        doi_n = norm_doi(r.get("OriginalPaperDOI"))
        oar = oa_by_doi.get(doi_n)
        ry = int(rd.loc[r.name].year)
        rec = {
            "Record ID": int(float(r["Record ID"])),
            "Title": r.get("Title", ""),
            "Journal": str(r.get("Journal") or ""),
            "Publisher": str(r.get("Publisher") or "Unknown"),
            "RetractionDate": r.get("RetractionDate", ""),
            "OriginalPaperDate": r.get("OriginalPaperDate", ""),
            "latency_years": float(lat.loc[r.name]),
            "OriginalPaperDOI": r.get("OriginalPaperDOI", ""),
            "RetractionNature": r.get("RetractionNature", ""),
            "author_count": count_authors(r.get("Author")),
            "first_country": None,
            "subject_group": subject_group(r.get("Subject")),
            "pub_year": int(od.loc[r.name].year),
            "pub_decade": int(od.loc[r.name].year // 10) * 10,
            "doi_norm": doi_n,
            "oa_id": (oar or {}).get("id"),
            "oa_pub_year": int(od.loc[r.name].year),
            "retraction_year": ry,
            "exposure_years": (pd.Timestamp("2026-09-14")
                               - rd.loc[r.name]).days / 365.25,
            "Subject": str(r.get("Subject") or ""),
            "Institution": str(r.get("Institution") or ""),
            "Country": str(r.get("Country") or ""),
            "Author": str(r.get("Author") or ""),
            "Reason": str(r.get("Reason") or ""),
            "over30y_excluded": 1,
            "oa_cby": int(oar is not None),
        }
        ac = rec["author_count"]
        rec["log_authors"] = float(
            np.log1p(ac if not pd.isna(ac) else med_authors))
        reason = str(r.get("Reason") or "").lower()
        rec["Paper_Mill"] = int("paper mill" in reason)
        rec["Image_Issue"] = int("image" in reason)
        rec["Misconduct_Data"] = int(("falsification" in reason)
                                     or ("fabrication" in reason))
        rec["Plagiarism"] = int("plagiarism" in reason)
        rec["Fake_Peer_Review"] = int("peer review" in reason)
        rec["Honest_Error"] = int("error in" in reason)
        rec["Publisher_Cluster"] = (rec["Publisher"] if rec["Publisher"]
                                    in top20 else "Other_Publisher")
        cl = [x.strip() for x in str(r.get("Country") or "").split(";")
              if x.strip()]
        rec["first_country"] = cl[0] if cl else "Unknown"
        yrs = {}
        if oar is not None:
            for item in (oar.get("counts_by_year") or []):
                if isinstance(item, dict) and item.get("year") is not None:
                    yrs["cite_y%d" % int(item["year"])] = \
                        item.get("cited_by_count", 0) or 0
            rec["pre_retraction_citations"] = float(
                sum(c for y, c in yrs.items()
                    if int(y[6:]) < ry))
            rec["post_retraction_citations"] = float(
                sum(c for y, c in yrs.items() if int(y[6:]) >= ry))
            rec["pre_cite_rate"] = (
                rec["pre_retraction_citations"] / rec["latency_years"]
                if rec["latency_years"] > 0 else 0.0)
            rec["oa_cited_by_count"] = oar.get("cited_by_count")
        else:
            rec["pre_retraction_citations"] = np.nan
            rec["post_retraction_citations"] = np.nan
            rec["pre_cite_rate"] = np.nan
            rec["oa_cited_by_count"] = np.nan
        rows.append(rec)
        year_dicts.append(yrs)

    ex = pd.DataFrame(rows)
    eydf = pd.DataFrame(year_dicts, index=ex.index)
    allcols = sorted(set(ydf.columns) | set(eydf.columns))
    ydf = ydf.reindex(columns=allcols)
    eydf = eydf.reindex(columns=allcols)
    master = pd.concat([en, pd.concat([ex, eydf], axis=1)], ignore_index=True,
                       sort=False)
    master.to_csv(MASTER, index=False, encoding="utf-8")
    log("master written: %s  (%d rows x %d cols, %.1f MB)"
        % (MASTER, len(master), master.shape[1], MASTER.stat().st_size / 1e6))


# =============================================================================
# Reproduction pipeline (default mode)
# =============================================================================
def cby_from_wide(df):
    """Per-record nonzero citation-year dict from the wide cite_yYYYY columns."""
    cite_cols = [c for c in df.columns if c.startswith("cite_y")]
    cby = {}
    for col in cite_cols:
        year = int(col[6:])
        s = df[col]
        nz = s.notna() & (s != 0)
        for rid, v in zip(df.loc[nz, "Record ID"], s[nz]):
            cby.setdefault(rid, {})[year] = float(v)
    return cby, cite_cols


def run_nb(frame, exog, y_col="post_retraction_citations",
           offset_col="log_offset", label="", wanted=None,
           alpha_mode="nb2_ratio"):
    """Negative-binomial GLM with cluster-robust covariance (Publisher).

    alpha_mode:
      nb1_formula : ((y-mu)^2 - y)/mu averaged  — the ORIGINAL code's
                    NB1 moment estimator (inconsistent for NB2; reported for
                    the Comment 6 comparison only)
      nb2_ratio   : sum((y-mu)^2 - y)/sum(mu^2) — the NB2-consistent moment
                    estimator used in the revision
    """
    sub = frame[frame[y_col].notna() & frame[offset_col].notna()].copy()
    sub[y_col] = sub[y_col].round().astype(int)
    sub = sub[sub[y_col] >= 0]
    y = sub[y_col].values.astype(float)
    X = sm.add_constant(sub[exog].values.astype(float))
    offset = sub[offset_col].values.astype(float)
    groups = sub["Publisher"].values
    pois = sm.GLM(y, X, family=sm.families.Poisson(), offset=offset).fit()
    mu = pois.predict(X, offset=offset)
    if alpha_mode == "nb1_formula":
        alpha = float((((y - mu) ** 2 - y) / mu).mean())
    else:
        alpha = float(((y - mu) ** 2 - y).sum() / (mu ** 2).sum())
    nb = sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=alpha),
                offset=offset).fit(cov_type="cluster",
                                   cov_kwds={"groups": groups})
    names = ["Intercept"] + exog
    out = {"_N": len(sub), "_G": len(pd.unique(groups)), "_alpha": alpha,
           "_res": nb, "_names": names}
    for v in (wanted or exog):
        if v in names:
            i = names.index(v)
            b, se, pv = (float(nb.params[i]), float(nb.bse[i]),
                         float(nb.pvalues[i]))
            out[v] = dict(coef=b, se=se, est=np.exp(b),
                          lo=np.exp(b - 1.96 * se), hi=np.exp(b + 1.96 * se),
                          p=pv)
    log("NB %-26s [%s]: N=%d clusters=%d alpha=%.3f"
        % (label, alpha_mode, len(sub), out["_G"], alpha))
    return out


# ---- embedded R scripts (paths filled with the work directory) -------------
R_JOINT_WALD = r'''
# Independent R coxph verification of every joint country test
suppressPackageStartupMessages(library(survival))
base_dir <- "{{WORK}}"
dat <- read.csv(file.path(base_dir, "cox_design.csv"),
                check.names = FALSE, fileEncoding = "UTF-8")
dat$event <- 1
cat("design rows:", nrow(dat), " cols:", ncol(dat), "\n")

bt <- function(x) sprintf("`%s`", x)
CTY <- paste0("cty_", c("China", "India", "Iran", "Japan", "South_Korea",
                        "United_Kingdom", "Germany", "Other", "Unknown"))
FCTY <- paste0("fcty_", c("China", "India", "Iran", "Japan", "South_Korea",
                          "United_Kingdom", "Germany", "Other", "Unknown"))
SUBJ <- grep("^Subject_", names(dat), value = TRUE)
DECD <- grep("^Decade_", names(dat), value = TRUE)
REAS <- c("Paper_Mill", "Image_Issue", "Misconduct_Data", "Plagiarism",
          "Fake_Peer_Review", "Honest_Error")
PUBC <- grep("^PubC_", names(dat), value = TRUE)
S4_TERMS <- c(CTY, "intl_collab", SUBJ, DECD, REAS, "log_authors_c",
              "log_pre_cite_rate")
S5_TERMS <- c(S4_TERMS, PUBC)

fit_and_extract <- function(model, terms, subset_idx = NULL, strata = NULL,
                            country_block = CTY, cluster_col = "Pub_code") {
  d <- if (is.null(subset_idx)) dat else dat[subset_idx, , drop = FALSE]
  # drop columns that are constant within the estimation sample (e.g. the
  # paper-mill dummy in V2, the 2020s decade dummy in V3, cty_Unknown and
  # intl_collab in V5) so the design stays full rank, as in the manuscript
  terms <- terms[vapply(terms, function(t) {
    v <- d[[t]]; length(unique(v[!is.na(v)])) > 1 }, TRUE)]
  rhs <- paste(bt(terms), collapse = " + ")
  if (!is.null(strata)) rhs <- paste(rhs, "+ strata(J_code)")
  f <- as.formula(paste("Surv(latency_years, event) ~", rhs))
  fit <- coxph(f, data = d, cluster = d[[cluster_col]], ties = "efron")
  b <- coef(fit); V <- vcov(fit); se <- sqrt(diag(V))
  n <- fit$n; ncl <- length(unique(d[[cluster_col]]))
  cc <- fit$concordance
  conc <- as.numeric(cc[1] / (cc[1] + cc[2]))
  out <- data.frame()
  for (t in names(b)) {
    out <- rbind(out, data.frame(
      model = model, term = t, hr = exp(b[[t]]),
      lo = exp(b[[t]] - 1.96 * se[[t]]),
      hi = exp(b[[t]] + 1.96 * se[[t]]),
      p = 2 * pnorm(-abs(b[[t]] / se[[t]])),
      n = n, clusters = ncl, concordance = conc,
      stringsAsFactors = FALSE))
  }
  out <- rbind(out, data.frame(
    model = model, term = "_concordance", hr = conc, lo = NA, hi = NA,
    p = NA, n = n, clusters = ncl, concordance = conc,
    stringsAsFactors = FALSE))
  if (!is.null(country_block)) {
    idx <- which(names(b) %in% country_block)
    if (length(idx) > 0) {
      bb <- b[idx]; VV <- V[idx, idx, drop = FALSE]
      wald <- as.numeric(t(bb) %*% solve(VV) %*% bb)
      dfree <- length(idx)
      pval <- pchisq(wald, dfree, lower.tail = FALSE)
      out <- rbind(out, data.frame(
        model = model, term = "_joint_country_wald", hr = wald,
        lo = dfree, hi = pval, p = pval, n = n, clusters = ncl,
        concordance = conc, stringsAsFactors = FALSE))
    }
  }
  cat(sprintf("%-34s n=%6d clusters=%4d conc=%.3f\n",
              model, n, ncl, conc))
  out
}

res <- data.frame()
res <- rbind(res, fit_and_extract("S1 country only", c(CTY, "intl_collab")))
res <- rbind(res, fit_and_extract("S2 + subject, decade",
                                  c(CTY, "intl_collab", SUBJ, DECD)))
res <- rbind(res, fit_and_extract("S3 + reasons",
                                  c(CTY, "intl_collab", SUBJ, DECD, REAS)))
res <- rbind(res, fit_and_extract("S4 + authors, visibility", S4_TERMS))
res <- rbind(res, fit_and_extract("S5 + publisher-cluster FE", S5_TERMS))
res <- rbind(res, fit_and_extract("S6 within-journal", S4_TERMS,
                                  subset_idx = dat$hb == 1, strata = "J_code"))
res <- rbind(res, fit_and_extract("S5c S5 on S6 sample", S5_TERMS,
                                  subset_idx = dat$hb == 1))
res <- rbind(res, fit_and_extract("S4b authors, no visibility",
                                  c(CTY, "intl_collab", SUBJ, DECD, REAS,
                                    "log_authors_c")))
res <- rbind(res, fit_and_extract("S5b publisher FE, no visibility",
                                  c(CTY, "intl_collab", SUBJ, DECD, REAS,
                                    "log_authors_c", PUBC)))
res <- rbind(res, fit_and_extract("V1b excl. batch (imprint-year)", S4_TERMS,
                                  subset_idx = dat$batch_event_raw == 0))
res <- rbind(res, fit_and_extract(
  "V5b China-any replaces countries",
  c("china_any", SUBJ, DECD, REAS, "log_authors_c", "log_pre_cite_rate"),
  subset_idx = dat$intl_collab == 1, country_block = NULL))
res <- rbind(res, fit_and_extract("FA-S1 first-author country",
                                  c(FCTY, "intl_collab"), country_block = FCTY))
res <- rbind(res, fit_and_extract("FA-S2 + subject, decade",
                                  c(FCTY, "intl_collab", SUBJ, DECD),
                                  country_block = FCTY))
res <- rbind(res, fit_and_extract("FA-S5 + publisher FE",
                                  c(FCTY, "intl_collab", SUBJ, DECD, REAS,
                                    "log_authors_c", "log_pre_cite_rate", PUBC),
                                  country_block = FCTY))
res <- rbind(res, fit_and_extract("FA-S6 within-journal",
                                  c(FCTY, "intl_collab", SUBJ, DECD, REAS,
                                    "log_authors_c", "log_pre_cite_rate"),
                                  subset_idx = dat$hb == 1, strata = "J_code",
                                  country_block = FCTY))
# ---- robustness variants (Table S2; V1b and V5b already above) ----------
res <- rbind(res, fit_and_extract("V1 excl. batch events", S4_TERMS,
                                  subset_idx = dat$batch_event == 0))
res <- rbind(res, fit_and_extract("V2 excl. paper mill", S4_TERMS,
                                  subset_idx = dat$Paper_Mill == 0))
res <- rbind(res, fit_and_extract("V3 cohort pub<=2016 (10y)", S4_TERMS,
                                  subset_idx = dat$pub_year <= 2016))
res <- rbind(res, fit_and_extract("V4 cohort pub<=2021 (5y)", S4_TERMS,
                                  subset_idx = dat$pub_year <= 2021))
res <- rbind(res, fit_and_extract("V5 international only",
                                  c(S4_TERMS, "china_any"),
                                  subset_idx = dat$intl_collab == 1))
# ---- duplicate-DOI sensitivity models (Table S11) -----------------------
# one record per DOI, keeping the lowest Record ID (earliest entry)
dk <- dat$keep_doi == 1
res <- rbind(res, fit_and_extract("D1 S1, one record per DOI",
                                  c(CTY, "intl_collab"), subset_idx = dk))
res <- rbind(res, fit_and_extract("D2 S2, one record per DOI",
                                  c(CTY, "intl_collab", SUBJ, DECD),
                                  subset_idx = dk))
res <- rbind(res, fit_and_extract("D5 S5, one record per DOI", S5_TERMS,
                                  subset_idx = dk))
res <- rbind(res, fit_and_extract("D6 S6 within-journal, one per DOI",
                                  S4_TERMS, subset_idx = dk & dat$hb == 1,
                                  strata = "J_code"))
res <- rbind(res, fit_and_extract("D5c S5, DOI-clustered var", S5_TERMS,
                                  cluster_col = "doi_code"))
write.csv(res, file.path(base_dir, "r_joint_wald_results.csv"),
          row.names = FALSE)
cat("written: r_joint_wald_results.csv (", nrow(res), "rows )\n")
s6 <- res[res$model == "S6 within-journal" &
          res$term == "_joint_country_wald", ]
cat(sprintf("\n=== S6 joint country test (R coxph, cluster-robust) ===\n"))
cat(sprintf("chi2 = %.2f, df = %d, P = %.4f\n", s6$hr, s6$lo, s6$p))
'''

R_ZPH_WIDTH = r'''
# cox.zph PH tests (S4, S5, S6, FA-S6) + joint Wald re-verification
# + TV1 zero-length interval width sensitivity (0.5 / 1 month / 1 day)
suppressPackageStartupMessages(library(survival))
base_dir <- "{{WORK}}"
options(width = 200)

dat <- read.csv(file.path(base_dir, "cox_design.csv"),
                check.names = FALSE, fileEncoding = "UTF-8")
dat$event <- 1
cat("design rows:", nrow(dat), "\n")

CTY <- paste0("cty_", c("China","India","Iran","Japan","South_Korea",
                        "United_Kingdom","Germany","Other","Unknown"))
FCTY <- paste0("fcty_", c("China","India","Iran","Japan","South_Korea",
                          "United_Kingdom","Germany","Other","Unknown"))
SUBJ <- grep("^Subject_", names(dat), value = TRUE)
DECD <- grep("^Decade_", names(dat), value = TRUE)
REAS <- c("Paper_Mill","Image_Issue","Misconduct_Data","Plagiarism",
          "Fake_Peer_Review","Honest_Error")
PUBC <- grep("^PubC_", names(dat), value = TRUE)
S4_TERMS <- c(CTY, "intl_collab", SUBJ, DECD, REAS, "log_authors_c",
              "log_pre_cite_rate")
S5_TERMS <- c(S4_TERMS, PUBC)
FA_S6_TERMS <- c(FCTY, "intl_collab", SUBJ, DECD, REAS, "log_authors_c",
                 "log_pre_cite_rate")

jw <- function(fit, block) {
  b <- coef(fit)[block]; V <- vcov(fit)[block, block, drop = FALSE]
  chi2 <- as.numeric(t(b) %*% solve(V) %*% b)
  c(chi2 = chi2, df = length(block),
    p = pchisq(chi2, length(block), lower.tail = FALSE))
}
zph_report <- function(tag, fit) {
  cat("\n===== cox.zph:", tag, "=====\n")
  z <- cox.zph(fit, transform = "rank")
  print(z)
  cat("GLOBAL chi2 =", round(z$table[nrow(z$table),1], 1),
      " df =", round(z$table[nrow(z$table),2], 0), "\n")
  invisible(z)
}

cat("\n########## S4 (full sample) ##########\n")
fit_s4 <- coxph(as.formula(paste("Surv(latency_years, event) ~",
      paste(sprintf("`%s`", S4_TERMS), collapse=" + "))),
      data = dat, cluster = Pub_code, ties = "efron")
z4 <- zph_report("S4", fit_s4)
cat("S4 joint: ", jw(fit_s4, CTY), "\n")

cat("\n########## S5 (full sample) ##########\n")
fit_s5 <- coxph(as.formula(paste("Surv(latency_years, event) ~",
      paste(sprintf("`%s`", S5_TERMS), collapse=" + "))),
      data = dat, cluster = Pub_code, ties = "efron")
z5 <- zph_report("S5", fit_s5)
cat("S5 joint: ", jw(fit_s5, CTY), "\n")

cat("\n########## S6 within-journal (stratified) ##########\n")
hb <- dat$hb == 1
fit_s6 <- coxph(as.formula(paste("Surv(latency_years, event) ~",
      paste(sprintf("`%s`", S4_TERMS), collapse=" + "), "+ strata(J_code)")),
      data = dat[hb, ], cluster = Pub_code, ties = "efron")
z6 <- zph_report("S6", fit_s6)
cat("S6 joint: ", jw(fit_s6, CTY), "\n")

cat("\n########## S5b / S5c joint re-verification ##########\n")
fit_s5b <- coxph(as.formula(paste("Surv(latency_years, event) ~",
      paste(sprintf("`%s`", c(CTY,"intl_collab",SUBJ,DECD,REAS,
                               "log_authors_c",PUBC)), collapse=" + "))),
      data = dat, cluster = Pub_code, ties = "efron")
cat("S5b joint: ", jw(fit_s5b, CTY), "\n")
fit_s5c <- coxph(as.formula(paste("Surv(latency_years, event) ~",
      paste(sprintf("`%s`", S5_TERMS), collapse=" + "))),
      data = dat[hb, ], cluster = Pub_code, ties = "efron")
cat("S5c joint: ", jw(fit_s5c, CTY), "\n")

cat("\n########## FA-S5 / FA-S6 joint re-verification ##########\n")
fit_fa5 <- coxph(as.formula(paste("Surv(latency_years, event) ~",
      paste(sprintf("`%s`", c(FA_S6_TERMS, PUBC)), collapse=" + "))),
      data = dat, cluster = Pub_code, ties = "efron")
cat("FA-S5 joint: ", jw(fit_fa5, FCTY), "\n")
fit_fa6 <- coxph(as.formula(paste("Surv(latency_years, event) ~",
      paste(sprintf("`%s`", FA_S6_TERMS), collapse=" + "),
      "+ strata(J_code)")),
      data = dat[hb, ], cluster = Pub_code, ties = "efron")
zfa6 <- zph_report("FA-S6", fit_fa6)
cat("FA-S6 joint: ", jw(fit_fa6, FCTY), "\n")

cat("\n########## TV1 zero-length width sensitivity ##########\n")
iv <- read.csv(file.path(base_dir, "tv_intervals.csv"),
               stringsAsFactors = FALSE)
cat("intervals:", nrow(iv), " zero-length:", sum(iv$stop <= iv$start), "\n")
iv$cluster <- factor(iv$cluster); iv$stratum <- factor(iv$stratum)
f1 <- as.formula(paste("Surv(start, stop, event) ~ tv_log_vis +",
      paste(c(CTY, "intl_collab", REAS, "log_authors_c"), collapse = " + "),
      "+ strata(stratum)"))
for (w in c(0.5, 1/12, 1/365.25)) {
  ivw <- iv
  zr <- ivw$stop <= ivw$start
  ivw$stop[zr] <- ivw$start[zr] + w
  fitw <- coxph(f1, data = ivw, cluster = cluster, ties = "efron")
  s <- summary(fitw)$coefficients
  i <- match("tv_log_vis", rownames(s))
  cat(sprintf("width = %.6f : tv_log_vis HR = %.4f (robust se %.4f) ; ",
              w, exp(s[i,1]), s[i,"robust se"]))
  cat("country joint: ", jw(fitw, CTY), "\n")
}
cat("\nDONE zph + width\n")
'''

R_CAP_RELAXED = r'''
# 30-year cap relaxed: re-estimate S1/S4/S5/S6 on the augmented sample
suppressPackageStartupMessages(library(survival))
base_dir <- "{{WORK}}"
options(width = 200)

dat <- read.csv(file.path(base_dir, "cox_design_plus.csv"),
                check.names = FALSE, fileEncoding = "UTF-8")
dat$event <- 1
cat("augmented design rows:", nrow(dat), "\n")
cat("hb subsample:", sum(dat$hb), "\n")

CTY <- paste0("cty_", c("China","India","Iran","Japan","South_Korea",
                        "United_Kingdom","Germany","Other","Unknown"))
SUBJ <- grep("^Subject_", names(dat), value = TRUE)
DECD <- grep("^Decade_", names(dat), value = TRUE)
REAS <- c("Paper_Mill","Image_Issue","Misconduct_Data","Plagiarism",
          "Fake_Peer_Review","Honest_Error")
PUBC <- grep("^PubC_", names(dat), value = TRUE)
S4_TERMS <- c(CTY, "intl_collab", SUBJ, DECD, REAS, "log_authors_c",
              "log_pre_cite_rate")
S5_TERMS <- c(S4_TERMS, PUBC)

jw <- function(fit, block) {
  b <- coef(fit)[block]; V <- vcov(fit)[block, block, drop = FALSE]
  chi2 <- as.numeric(t(b) %*% solve(V) %*% b)
  c(chi2 = chi2, df = length(block),
    p = pchisq(chi2, length(block), lower.tail = FALSE))
}
row <- function(fit, t) {
  s <- summary(fit)$coefficients
  i <- match(t, rownames(s))
  c(hr = exp(s[i,1]), lo = exp(s[i,1] - 1.96*s[i,"robust se"]),
    hi = exp(s[i,1] + 1.96*s[i,"robust se"]), p = s[i, ncol(s)])
}

hb <- dat$hb == 1
cat("\n--- S1 cap-relaxed (N =", nrow(dat), ") ---\n")
f1 <- coxph(as.formula(paste("Surv(latency_years, event) ~",
      paste(sprintf("`%s`", c(CTY,"intl_collab")), collapse=" + "))),
      data = dat, cluster = Pub_code, ties = "efron")
cat("China:"); print(round(row(f1, "cty_China"), 3))
cat("Japan:"); print(round(row(f1, "cty_Japan"), 3))
cat("joint:"); print(jw(f1, CTY))

cat("\n--- S4 cap-relaxed ---\n")
f4 <- coxph(as.formula(paste("Surv(latency_years, event) ~",
      paste(sprintf("`%s`", S4_TERMS), collapse=" + "))),
      data = dat, cluster = Pub_code, ties = "efron")
cat("China:"); print(round(row(f4, "cty_China"), 3))
cat("Japan:"); print(round(row(f4, "cty_Japan"), 3))
cat("joint:"); print(jw(f4, CTY))

cat("\n--- S5 cap-relaxed ---\n")
f5 <- coxph(as.formula(paste("Surv(latency_years, event) ~",
      paste(sprintf("`%s`", S5_TERMS), collapse=" + "))),
      data = dat, cluster = Pub_code, ties = "efron")
cat("China:"); print(round(row(f5, "cty_China"), 3))
cat("Japan:"); print(round(row(f5, "cty_Japan"), 3))
cat("joint:"); print(jw(f5, CTY))

cat("\n--- S6 cap-relaxed (hb subsample, stratified) ---\n")
f6 <- coxph(as.formula(paste("Surv(latency_years, event) ~",
      paste(sprintf("`%s`", S4_TERMS), collapse=" + "), "+ strata(J_code)")),
      data = dat[hb, ], cluster = Pub_code, ties = "efron")
cat("China:"); print(round(row(f6, "cty_China"), 3))
cat("Japan:"); print(round(row(f6, "cty_Japan"), 3))
cat("joint:"); print(jw(f6, CTY))
cat("DONE cap-relaxed\n")
'''


R_EV_TV = r'''
# Early-visibility specifications (Table S3, Fig. 3) and the
# time-varying counting-process Cox models (Table S4)
suppressPackageStartupMessages(library(survival))
base_dir <- "{{WORK}}"
options(width = 200)

dat <- read.csv(file.path(base_dir, "cox_design.csv"),
                check.names = FALSE, fileEncoding = "UTF-8")
dat$event <- 1
bt <- function(x) sprintf("`%s`", x)
CTY <- paste0("cty_", c("China","India","Iran","Japan","South_Korea",
                        "United_Kingdom","Germany","Other","Unknown"))
SUBJ <- grep("^Subject_", names(dat), value = TRUE)
DECD <- grep("^Decade_", names(dat), value = TRUE)
REAS <- c("Paper_Mill","Image_Issue","Misconduct_Data","Plagiarism",
          "Fake_Peer_Review","Honest_Error")
BASE <- c(CTY, "intl_collab", SUBJ, DECD, REAS, "log_authors_c")

keep_cols <- function(terms, d) {
  terms[vapply(terms, function(t) {
    v <- d[[t]]; length(unique(v[!is.na(v)])) > 1 }, TRUE)]
}
conc_of <- function(fit) {
  cc <- fit$concordance
  as.numeric(cc[1] / (cc[1] + cc[2]))
}
jw <- function(fit, block) {
  b <- coef(fit)[block]; V <- vcov(fit)[block, block, drop = FALSE]
  keep <- !is.na(b)
  b <- b[keep]; V <- V[keep, keep, drop = FALSE]
  chi2 <- as.numeric(t(b) %*% solve(V) %*% b)
  c(chi2 = chi2, df = length(b),
    p = pchisq(chi2, length(b), lower.tail = FALSE))
}
row_of <- function(model, term, fit, n, ncl, conc) {
  s <- summary(fit)$coefficients
  i <- match(term, rownames(s))
  b <- s[i, 1]; rse <- s[i, "robust se"]
  data.frame(model = model, term = term, hr = exp(b),
             lo = exp(b - 1.96 * rse), hi = exp(b + 1.96 * rse),
             p = s[i, ncol(s)], n = n, clusters = ncl,
             concordance = conc, stringsAsFactors = FALSE)
}

# ---------------- EV1-EV4: early-window visibility -----------------------
ev <- data.frame()
run_ev <- function(model, vis, subset_idx = NULL) {
  d <- if (is.null(subset_idx)) dat else dat[subset_idx, , drop = FALSE]
  terms <- keep_cols(c(BASE, vis), d)
  f <- as.formula(paste("Surv(latency_years, event) ~",
                        paste(bt(terms), collapse = " + ")))
  fit <- coxph(f, data = d, cluster = d$Pub_code, ties = "efron")
  n <- fit$n; ncl <- length(unique(d$Pub_code)); conc <- conc_of(fit)
  ev <<- rbind(ev, row_of(model, vis, fit, n, ncl, conc))
  cat(sprintf("%-26s n=%6d clusters=%4d  HR(%s)=%.3f\n",
              model, n, ncl, vis, exp(coef(fit)[[vis]])))
  fit
}
f_ev1 <- run_ev("EV1 early 2-y window", "z_early2")
f_ev2 <- run_ev("EV2 clean subsample", "z_early2",
                subset_idx = dat$latency_years >= 2)
f_ev3 <- run_ev("EV3 early 1-y window", "z_early1")
f_ev4 <- run_ev("EV4 lifetime rate", "log_pre_cite_rate")

# ---------------- EV5: country x early-visibility interactions -----------
INT <- c(paste0(CTY, "__x__z_early2"), "intl_collab__x__z_early2")
for (c0 in CTY) {
  dat[[paste0(c0, "__x__z_early2")]] <- dat[[c0]] * dat$z_early2
}
dat[["intl_collab__x__z_early2"]] <- dat$intl_collab * dat$z_early2
terms5 <- keep_cols(c(BASE, "z_early2", INT), dat)
f5 <- coxph(as.formula(paste("Surv(latency_years, event) ~",
      paste(bt(terms5), collapse = " + "))),
      data = dat, cluster = dat$Pub_code, ties = "efron")
n5 <- f5$n; nc5 <- length(unique(dat$Pub_code)); cc5 <- conc_of(f5)
for (t in INT) {
  ev <- rbind(ev, row_of("EV5 interaction", t, f5, n5, nc5, cc5))
}
j5 <- jw(f5, INT)
ev <- rbind(ev, data.frame(model = "EV5 interaction",
                           term = "_joint_interaction_wald", hr = j5[1],
                           lo = j5[2], hi = j5[3], p = j5[3], n = n5,
                           clusters = nc5, concordance = cc5,
                           stringsAsFactors = FALSE))
cat(sprintf("EV5 joint interaction Wald: chi2=%.2f df=%d p=%.3f\n",
            j5[1], j5[2], j5[3]))
write.csv(ev, file.path(base_dir, "r4_ev_results.csv"), row.names = FALSE)

# ---------------- TV1 / TV2 / TV4 on the interval data -------------------
iv <- read.csv(file.path(base_dir, "tv_intervals.csv"),
               stringsAsFactors = FALSE)
iv$cluster <- factor(iv$cluster)
iv$stratum <- factor(iv$stratum)
zr <- iv$stop <= iv$start
iv$stop[zr] <- iv$start[zr] + 0.5
cat("intervals:", nrow(iv), " widened zero-length:", sum(zr), "\n")
TVC <- c(CTY, "intl_collab", REAS, "log_authors_c")
tv <- data.frame()

f_tv1 <- coxph(as.formula(paste("Surv(start, stop, event) ~ tv_log_vis +",
      paste(bt(TVC), collapse = " + "), "+ strata(stratum)")),
      data = iv, cluster = iv$cluster, ties = "efron")
n1 <- f_tv1$n; g1 <- length(unique(iv$cluster)); c1 <- conc_of(f_tv1)
tv <- rbind(tv, row_of("TV1 time-varying", "tv_log_vis", f_tv1, n1, g1, c1))
jt1 <- jw(f_tv1, CTY)
tv <- rbind(tv, data.frame(model = "TV1 time-varying",
                           term = "_joint_country_wald", hr = jt1[1],
                           lo = jt1[2], hi = jt1[3], p = jt1[3], n = n1,
                           clusters = g1, concordance = c1,
                           stringsAsFactors = FALSE))
cat(sprintf("TV1: HR=%.4f (%.3f, %.3f) joint=%.1f conc=%.3f\n",
            exp(coef(f_tv1)[["tv_log_vis"]]), 1, 1, jt1[1], c1))

INTTV <- c(paste0(CTY, "__x__tv"), "intl_collab__x__tv")
for (c0 in CTY) {
  iv[[paste0(c0, "__x__tv")]] <- iv[[c0]] * iv$tv_log_vis
}
iv[["intl_collab__x__tv"]] <- iv$intl_collab * iv$tv_log_vis
f_tv2 <- coxph(as.formula(paste("Surv(start, stop, event) ~ tv_log_vis +",
      paste(bt(c(TVC, INTTV)), collapse = " + "), "+ strata(stratum)")),
      data = iv, cluster = iv$cluster, ties = "efron")
n2 <- f_tv2$n; g2 <- length(unique(iv$cluster)); c2 <- conc_of(f_tv2)
for (t in INTTV) {
  tv <- rbind(tv, row_of("TV2 interactions", t, f_tv2, n2, g2, c2))
}
jt2 <- jw(f_tv2, INTTV)
tv <- rbind(tv, data.frame(model = "TV2 interactions",
                           term = "_joint_interaction_wald", hr = jt2[1],
                           lo = jt2[2], hi = jt2[3], p = jt2[3], n = n2,
                           clusters = g2, concordance = c2,
                           stringsAsFactors = FALSE))
cat(sprintf("TV2 joint interaction Wald: chi2=%.1f df=%d\n", jt2[1], jt2[2]))

f_tv4 <- coxph(as.formula(paste("Surv(start, stop, event) ~",
      "log_pre_cite_rate_w +", paste(bt(TVC), collapse = " + "),
      "+ strata(stratum)")),
      data = iv, cluster = iv$cluster, ties = "efron")
n4 <- f_tv4$n; g4 <- length(unique(iv$cluster)); c4 <- conc_of(f_tv4)
tv <- rbind(tv, row_of("TV4 static rate", "log_pre_cite_rate_w", f_tv4,
                       n4, g4, c4))
cat(sprintf("TV4 static rate: HR=%.3f\n",
            exp(coef(f_tv4)[["log_pre_cite_rate_w"]])))
write.csv(tv, file.path(base_dir, "r4_tv_results.csv"), row.names = FALSE)
cat("DONE ev + tv\n")
'''


def run_rscript(template, script_name, log_name):
    wp = str(WORK).replace("\\", "/")
    script = template.replace("{{WORK}}", wp)
    rfile = WORK / script_name
    rfile.write_text(script, encoding="utf-8")
    rscript = shutil.which("Rscript")
    if rscript is None:
        raise RuntimeError("Rscript not found on PATH; install R >= 4.0 "
                           "with the survival package")
    log("running %s ..." % script_name)
    proc = subprocess.run([rscript, str(rfile)], capture_output=True,
                          text=True, cwd=str(WORK), timeout=3600)
    out = (proc.stdout or "") + (proc.stderr or "")
    (WORK / log_name).write_text(out, encoding="utf-8")
    if proc.returncode != 0:
        print(out[-3000:])
        raise RuntimeError("R script failed: " + script_name)
    return out


def parse_zph_log(txt):
    res = {}
    for m in re.finditer(
            r"===== cox\.zph: (S4|S5|S6|FA-S6) =====", txt):
        pass
    for m in re.finditer(
            r"GLOBAL chi2 = ([\d.]+)\s+df = (\d+)", txt):
        # order: S4, S5, S6, FA-S6 (as printed)
        res.setdefault("_globals", []).append(float(m.group(1)))
    for m in re.finditer(
            r"(S4|S5|S6|S5b|S5c|FA-S5|FA-S6) joint:\s+"
            r"([\d.eE+-]+)\s+(\d+)\s+([\d.eE+-]+)", txt):
        res[m.group(1) + "_joint"] = float(m.group(2))
    for m in re.finditer(
            r"width = ([\d.]+) : tv_log_vis HR = ([\d.]+)"
            r".*country joint:\s+([\d.eE+-]+)", txt):
        res.setdefault("_tv", []).append(
            (float(m.group(1)), float(m.group(2)), float(m.group(3))))
    for m in re.finditer(r"intervals: (\d+)\s+zero-length: (\d+)", txt):
        res["tv_rows"] = int(m.group(1))
        res["zero_length"] = int(m.group(2))
    return res


def parse_cap_log(txt):
    res = {}
    m = re.search(r"augmented design rows: (\d+)", txt)
    res["aug_rows"] = int(m.group(1))
    m = re.search(r"hb subsample: (\d+)", txt)
    res["hb"] = int(m.group(1))
    section = None
    lines = txt.splitlines()
    for i, ln in enumerate(lines):
        m = re.match(r"--- (S\d) cap-relaxed", ln)
        if m:
            section = m.group(1)
        if "chi2" in ln and "df" in ln and "p" in ln and ln.strip().startswith("joint:"):
            nums = re.findall(r"[\d.eE+-]+", lines[i + 1])
            if nums and section:
                res[section + "_joint"] = float(nums[0])
        if ln.startswith("China:") and section:
            nums = re.findall(r"[\d.]+", lines[i + 1])
            if nums:
                res[section + "_china_hr"] = float(nums[0])
    return res


# =============================================================================
# Main reproduction pipeline
# =============================================================================
def main():
    WORK.mkdir(parents=True, exist_ok=True)
    log("loading %s" % MASTER.name)
    master = pd.read_csv(MASTER, low_memory=False)
    df = master[master["over30y_excluded"] == 0].copy().reset_index(drop=True)
    extras_all = master[master["over30y_excluded"] == 1].copy()
    log("in-sample N=%d ; over-30y audit records=%d"
        % (len(df), len(extras_all)))
    check("design rows (in-sample N)", len(df))

    # ---- canonical variable construction ---------------------------------
    names = construct_core(df)
    COUNTRY_D = names["country_d"]
    FCOUNTRY_D = names["fcountry_d"]
    SUBJECT_D = names["subject_d"]
    DECADE_D = names["decade_d"]
    PUBC_D = names["pubc_d"]
    WLO, WHI = names["wlo"], names["whi"]

    # =====================================================================
    # 0b. Table 1 / Table S1: country descriptives
    # =====================================================================
    log("Building Table 1 / Table S1 descriptives ...")
    DESC_GROUPS = [("China", df["lead_country"] == "China"),
                   ("United States", df["lead_country"] == "United States"),
                   ("India", df["lead_country"] == "India"),
                   ("Iran", df["lead_country"] == "Iran"),
                   ("Japan", df["lead_country"] == "Japan"),
                   ("South Korea", df["lead_country"] == "South Korea"),
                   ("United Kingdom", df["lead_country"] == "United Kingdom"),
                   ("Germany", df["lead_country"] == "Germany"),
                   ("Egypt", df["lead_country"] == "Egypt"),
                   ("Australia", df["lead_country"] == "Australia"),
                   ("Canada", df["lead_country"] == "Canada"),
                   ("Other", df["country_cat"] == "Other"),
                   ("Unknown", df["country_cat"] == "Unknown")]

    def _desc_row(label, sub):
        return dict(
            Group=label, N=int(len(sub)),
            Share=round(100.0 * len(sub) / len(df), 1),
            Intl=round(100.0 * sub["intl_collab"].mean(), 1),
            MedianLatency=round(sub["latency_years"].median(), 2),
            MeanLatency=round(sub["latency_years"].mean(), 2),
            MedianPostCites=float(sub["post_retraction_citations"].median()),
            ZeroCites=round(100.0 * (sub["post_retraction_citations"]
                                     == 0).mean(), 1),
            PaperMill=round(100.0 * sub["Paper_Mill"].mean(), 1),
            Image=round(100.0 * sub["Image_Issue"].mean(), 1),
            FakeReview=round(100.0 * sub["Fake_Peer_Review"].mean(), 1))

    desc = [_desc_row(g, df[m]) for g, m in DESC_GROUPS]
    desc.append(_desc_row("International collaboration",
                          df[df["intl_collab"] == 1]))
    desc.append(_desc_row("Total", df))
    desc_df = pd.DataFrame(desc)
    desc_df.to_csv(WORK / "table_s1_descriptives.csv", index=False)
    t1 = desc_df[["Group", "N", "Share", "MedianLatency", "MedianPostCites",
                  "PaperMill", "FakeReview"]]
    t1.to_csv(WORK / "table1_country_profile.csv", index=False)
    log("table1_country_profile.csv / table_s1_descriptives.csv written")

    _china = desc_df[desc_df["Group"] == "China"].iloc[0]
    _japan = desc_df[desc_df["Group"] == "Japan"].iloc[0]
    _us = desc_df[desc_df["Group"] == "United States"].iloc[0]
    _tot = desc_df[desc_df["Group"] == "Total"].iloc[0]
    check("Table 1: China N", int(_china["N"]))
    check("Table 1: Japan N", int(_japan["N"]))
    check("Table 1: China median latency", float(_china["MedianLatency"]))
    check("Table 1: Japan median latency", float(_japan["MedianLatency"]))
    check("Table 1: US median latency", float(_us["MedianLatency"]))
    check("Table 1: sample median latency", float(_tot["MedianLatency"]))
    check("Latency mean", round(float(df["latency_years"].mean()), 2))
    check("Latency 90th percentile",
          round(float(df["latency_years"].quantile(0.9)), 2))
    check("Post citations median",
          float(df["post_retraction_citations"].median()))
    check("Post citations mean",
          round(float(df["post_retraction_citations"].mean()), 1))
    check("Post citations zero share (%)",
          round(100.0 * float((df["post_retraction_citations"] == 0).mean()), 1))
    check("Table 1: China paper mill (%)", float(_china["PaperMill"]))
    check("Table 1: China fake peer review (%)", float(_china["FakeReview"]))

    # batch-event statistics (Results, "Batch events" paragraph)
    _batch = df["batch_event"] == 1
    _cells = df[_batch].groupby(
        ["Publisher_Cluster", "retraction_year"]).ngroups
    check("Batch cells (>=200)", int(_cells))
    check("Batch papers", int(_batch.sum()))
    check("Batch share (%)", round(100.0 * _batch.mean(), 1))

    # ---- per-year citation counts ----------------------------------------
    cby, cite_cols = cby_from_wide(df)

    # ---- early-window visibility measures (Table S3, Fig. 3) -------------
    # citations received in calendar years [py, py+w-1] (w = window),
    # standardised as log1p z-scores within subject x decade cells
    pyr_e = df["oa_pub_year"].fillna(df["pub_year"]).astype(int)
    key_sd = (df["subject_group"].astype(str) + "|"
              + df["pub_decade_cat"].astype(str))

    def _early(rid, py, w):
        yrs = cby.get(rid) or {}
        return float(sum(yrs.get(py + k, 0) for k in range(w)))

    df["early1"] = [_early(r, int(y), 1)
                    for r, y in zip(df["Record ID"], pyr_e)]
    df["early2"] = [_early(r, int(y), 2)
                    for r, y in zip(df["Record ID"], pyr_e)]
    for _src, _dst in (("early2", "z_early2"), ("early1", "z_early1")):
        _lg = np.log1p(df[_src])
        df[_dst] = _lg.groupby(key_sd).transform(
            lambda s: (s - s.mean()) / s.std() if s.std() > 0 else 0.0)
    log("early-window visibility constructed "
        "(early2 median=%.1f)" % df["early2"].median())

    # =====================================================================
    # 1. Export cox_design.csv (static design matrix for R verification)
    # =====================================================================
    jc = df["Journal"].value_counts()
    HB = set(jc[jc >= 20].index)
    pub_codes = pd.factorize(df["Publisher"])[0]
    j_codes = pd.factorize(df["Journal"].astype(str))[0]
    design_cols = (["Record ID", "latency_years", "intl_collab", "china_any",
                    "log_authors_c", "log_pre_cite_rate", "batch_event",
                    "batch_event_raw"]
                   + COUNTRY_D + FCOUNTRY_D + SUBJECT_D + DECADE_D + REASONS
                   + PUBC_D)
    des = df[design_cols].copy()
    des["Pub_code"] = pub_codes
    des["J_code"] = j_codes
    des["hb"] = (df["Journal"].isin(HB)).astype(int)
    # additions for the paper-table models: early visibility, cohorts,
    # and the one-record-per-DOI (earliest entry) deduplication flag
    des["pub_year"] = df["pub_year"].astype(int)
    des["z_early1"] = df["z_early1"].astype(float)
    des["z_early2"] = df["z_early2"].astype(float)
    des["doi_code"] = pd.factorize(df["doi_norm"])[0]
    _dsort = df.sort_values("Record ID")
    _keep_map = dict(zip(_dsort["Record ID"],
                         (~_dsort["doi_norm"].duplicated()).astype(int)))
    des["keep_doi"] = [_keep_map[r] for r in df["Record ID"]]
    des.to_csv(WORK / "cox_design.csv", index=False)
    log("cox_design.csv exported: %d rows" % len(des))

    # =====================================================================
    # 2. Export tv_intervals.csv (annual counting-process expansion)
    # =====================================================================
    log("building annual counting-process intervals ...")
    pyr = df["oa_pub_year"].fillna(df["pub_year"]).astype(int)
    py_map = dict(zip(df["Record ID"], pyr))
    strat_map = (df["subject_group"].astype(str) + "|"
                 + df["pub_decade_cat"].astype(str))
    strat_map = dict(zip(df["Record ID"], strat_map))
    base_cols = {}
    for c in COUNTRY_D + ["intl_collab"] + REASONS + ["log_authors_c"]:
        base_cols[c] = dict(zip(df["Record ID"], df[c].astype(float)))
    clus_map = dict(zip(df["Record ID"], df["Publisher"]))

    out_rows = []
    for rid, lat in zip(df["Record ID"], df["latency_years"]):
        py = int(py_map[rid])
        n_iv = int(np.floor(lat)) + 1
        cum = 0.0
        row_base = {c: base_cols[c][rid] for c in base_cols}
        yrs = cby.get(rid, {})
        for j in range(n_iv):
            start = float(j)
            stop = float(min(j + 1, lat))
            if j == n_iv - 1:
                stop = float(lat)
            out_rows.append(dict(rid=rid, start=start, stop=stop,
                                 event=int(j == n_iv - 1),
                                 stratum=strat_map[rid],
                                 cluster=clus_map[rid],
                                 tv_log_vis=np.log1p(cum), **row_base))
            cum += float(yrs.get(py + j, 0))
    iv = pd.DataFrame(out_rows)
    # 20a: static pre-retraction citation rate (paper-level winsorisation)
    iv_rate = dict(zip(df["Record ID"], df["log_pre_cite_rate"]))
    iv["log_pre_cite_rate_w"] = [iv_rate[r] for r in iv["rid"]]
    iv.to_csv(WORK / "tv_intervals.csv", index=False)
    n_zero = int((iv["stop"] <= iv["start"]).sum())
    log("tv_intervals.csv exported: %d rows, %d zero-length"
        % (len(iv), n_zero))
    check("TV interval rows", len(iv))
    check("zero-length TV intervals", n_zero)

    # =====================================================================
    # 3. Comment 3: citation-window definition
    # =====================================================================
    log("Comment 3: citation-window split ...")
    same, post_strict, pre_strict, has_cby = [], [], [], []
    for o, ry, cb in zip(df["oa_cby"], df["retraction_year"], df["Record ID"]):
        if not o or ry is None or (isinstance(ry, float) and np.isnan(ry)):
            same.append(np.nan); post_strict.append(np.nan)
            pre_strict.append(np.nan); has_cby.append(0)
            continue
        yrs = cby.get(cb, {})
        ry = int(ry)
        same.append(float(yrs.get(ry, 0)))
        post_strict.append(float(sum(c for y, c in yrs.items() if y > ry)))
        pre_strict.append(float(sum(c for y, c in yrs.items() if y <= ry)))
        has_cby.append(1)
    df["cites_same_year"] = same
    df["post_strict"] = post_strict
    df["pre_strict"] = pre_strict

    post = df["post_retraction_citations"]
    sm_ = df["cites_same_year"]
    mask = post.notna() & (post > 0)
    share = (sm_[mask] / post[mask])
    log("  retraction-year citations / post count: median=%.1f%% "
        "mean=%.1f%% P90=%.1f%%" % (100 * share.median(),
                                    100 * share.mean(),
                                    100 * share.quantile(0.9)))
    log("  total post=%s ; same-year=%s (%.1f%%)"
        % ("{:,.0f}".format(post.sum()), "{:,.0f}".format(sm_.sum()),
           100 * sm_.sum() / post.sum()))
    check("retraction-year citation share (median)", float(share.median()))

    # =====================================================================
    # 4. Comment 6: NB2-consistent dispersion, corrected NB tables
    # =====================================================================
    log("Comment 6: corrected NB tables (NB2 moment dispersion) ...")
    NB_WANT = ["latency_years", "log_pre_cite_rate"] + COUNTRY_D + \
              ["intl_collab"]
    EX_NB1 = ["latency_years"] + COUNTRY_D + ["intl_collab"]
    EX_NB2 = EX_NB1 + SUBJECT_D + DECADE_D + REASONS + ["log_authors"]
    EX_NB3 = EX_NB2 + ["log_pre_cite_rate"]

    nbdf = df.copy()
    for c in COUNTRY_D + ["intl_collab"]:
        nbdf[c + "__x__lat"] = nbdf[c] * nbdf["latency_years"]
    INT_LAT = [c + "__x__lat" for c in COUNTRY_D + ["intl_collab"]]

    fits = {}
    fits["NB1 total"] = run_nb(df, EX_NB1, label="NB1 total", wanted=NB_WANT)
    fits["NB2 + composition"] = run_nb(df, EX_NB2, label="NB2 + composition",
                                       wanted=NB_WANT)
    fits["NB3 + visibility"] = run_nb(df, EX_NB3, label="NB3 + visibility",
                                      wanted=NB_WANT)
    fits["NB4 interactions"] = run_nb(nbdf, EX_NB3 + INT_LAT,
                                      label="NB4 interactions",
                                      wanted=NB_WANT + INT_LAT)
    for lab, key in [("NB1 corrected alpha", "NB1 total"),
                     ("NB2 corrected alpha", "NB2 + composition"),
                     ("NB3 corrected alpha", "NB3 + visibility"),
                     ("NB4 corrected alpha", "NB4 interactions")]:
        check(lab, round(fits[key]["_alpha"], 3))

    nb4 = fits["NB4 interactions"]
    res4, names4 = nb4["_res"], nb4["_names"]
    idx4 = [names4.index(v) for v in INT_LAT]
    b4 = res4.params[idx4]
    V4 = np.asarray(res4.cov_params())[np.ix_(idx4, idx4)]
    chi2_4 = float(b4 @ np.linalg.pinv(V4) @ b4)
    p_4 = float(1 - scs.chi2.cdf(chi2_4, len(idx4)))
    check("NB4 joint interaction Wald", round(chi2_4, 1))

    rows = []
    for lab in ["NB1 total", "NB2 + composition", "NB3 + visibility",
                "NB4 interactions"]:
        f = fits[lab]
        for v in NB_WANT + (INT_LAT if lab == "NB4 interactions" else []):
            if v in f and v in f["_names"]:
                r = f[v]
                rows.append(dict(Model=lab, Variable=v, N=f["_N"],
                                 clusters=f["_G"],
                                 alpha=round(f["_alpha"], 2),
                                 IRR=round(r["est"], 3), lo=round(r["lo"], 3),
                                 hi=round(r["hi"], 3), p=round(r["p"], 4)))
    rows.append(dict(Model="NB4 interactions",
                     Variable="_joint_interaction_wald", N=nb4["_N"],
                     clusters=nb4["_G"], alpha=round(nb4["_alpha"], 2),
                     IRR=round(chi2_4, 2), lo=len(idx4), hi=round(p_4, 4),
                     p=round(p_4, 4)))
    pd.DataFrame(rows).to_csv(WORK / "nb_corrected_full.csv", index=False)
    log("  nb_corrected_full.csv written (%d rows)" % len(rows))

    # country-specific slopes (Table S9 analog)
    Vfull = np.asarray(res4.cov_params())
    names_full = list(names4)
    i_lat = names_full.index("latency_years")
    b_lat = float(res4.params[i_lat])
    v_lat = float(Vfull[i_lat, i_lat])
    slope_rows = [dict(Group="United States (base slope)",
                       IRR=round(np.exp(b_lat), 3),
                       lo=round(np.exp(b_lat - 1.96 * np.sqrt(v_lat)), 3),
                       hi=round(np.exp(b_lat + 1.96 * np.sqrt(v_lat)), 3),
                       p=round(float(2 * (1 - scs.norm.cdf(
                           abs(b_lat / np.sqrt(v_lat))))), 4))]
    for c in COUNTRY_D:
        v_int = c + "__x__lat"
        if v_int not in names_full:
            continue
        j = names_full.index(v_int)
        b_int = float(res4.params[j])
        d = b_lat + b_int
        var_d = v_lat + Vfull[j, j] + 2.0 * Vfull[i_lat, j]
        se_d = np.sqrt(max(var_d, 0.0))
        slope_rows.append(dict(
            Group=c.replace("cty_", "").replace("_", " ")
            + " (domestic slope)", IRR=round(float(np.exp(d)), 3),
            lo=round(float(np.exp(d - 1.96 * se_d)), 3),
            hi=round(float(np.exp(d + 1.96 * se_d)), 3),
            p=round(float(2 * (1 - scs.norm.cdf(abs(d / se_d)))), 4)))
    j_int = names_full.index("intl_collab__x__lat")
    b_m = float(res4.params[j_int])
    se_m = float(np.sqrt(Vfull[j_int, j_int]))
    slope_rows.append(dict(
        Group="International collab (slope multiplier)",
        IRR=round(float(np.exp(b_m)), 3),
        lo=round(float(np.exp(b_m - 1.96 * se_m)), 3),
        hi=round(float(np.exp(b_m + 1.96 * se_m)), 3),
        p=round(float(2 * (1 - scs.norm.cdf(abs(b_m / se_m)))), 4)))
    slope_rows.append(dict(Group="Joint interaction Wald",
                           IRR=round(chi2_4, 2), lo=len(idx4),
                           hi=round(p_4, 4), p=round(p_4, 4)))
    pd.DataFrame(slope_rows).to_csv(WORK / "nb_slopes_corrected.csv",
                                    index=False)
    check("NB4 US base slope IRR",
          round(float(np.exp(b_lat)), 3))
    j = names_full.index("cty_United_Kingdom__x__lat")
    b_int = float(res4.params[j])
    d = b_lat + b_int
    check("NB4 UK slope IRR", round(float(np.exp(d)), 3))

    # =====================================================================
    # 5. Comment 3 (continued): strict-split sensitivity
    # =====================================================================
    log("Comment 3: strict-split NB3 (post = year > retraction_year) ...")
    pre_rate_s = df["pre_strict"] / df["latency_years"].clip(lower=0.25)
    lpcs = np.log1p(pre_rate_s)
    los, his = lpcs.quantile([0.01, 0.99])
    df["log_pre_cite_rate_strict"] = lpcs.clip(los, his)
    EX_NB3S = [c if c != "log_pre_cite_rate" else "log_pre_cite_rate_strict"
               for c in EX_NB3]
    f_strict = run_nb(df, EX_NB3S, y_col="post_strict",
                      label="NB3 strict-split",
                      wanted=["latency_years",
                              "log_pre_cite_rate_strict"] + COUNTRY_D
                      + ["intl_collab"])
    check("strict-split NB3 latency IRR",
          round(f_strict["latency_years"]["est"], 3))

    # =====================================================================
    # 6. Disclosure: deduplication check (one record per DOI)
    # =====================================================================
    log("Disclosure: dedup NB4 with corrected cluster-robust covariance ...")
    ddf = df.sort_values("Record ID").drop_duplicates(subset="doi_norm",
                                                      keep="first").copy()
    check("dedup N", len(ddf))
    for c in COUNTRY_D + ["intl_collab"]:
        ddf[c + "__x__lat"] = ddf[c] * ddf["latency_years"]
    exog_d = (["latency_years"] + COUNTRY_D + ["intl_collab"] + SUBJECT_D
              + DECADE_D + REASONS + ["log_authors", "log_pre_cite_rate"]
              + INT_LAT)
    fd = run_nb(ddf, exog_d, label="NB4 dedup")
    check("dedup NB4 alpha", round(fd["_alpha"], 3))
    resd, namesd = fd["_res"], fd["_names"]
    idxd = [namesd.index(v) for v in INT_LAT]
    bd = resd.params[idxd]
    Vd = np.asarray(resd.cov_params())[np.ix_(idxd, idxd)]
    chi2d = float(bd @ np.linalg.pinv(Vd) @ bd)
    check("dedup NB4 joint Wald", round(chi2d, 1))
    i_latd = namesd.index("latency_years")
    b_latd = float(resd.params[i_latd])
    v_latd = float(np.asarray(resd.cov_params())[i_latd, i_latd])
    check("dedup US base slope IRR", round(float(np.exp(b_latd)), 3))
    jd = namesd.index("cty_United_Kingdom__x__lat")
    Vfd = np.asarray(resd.cov_params())
    dd_ = b_latd + float(resd.params[jd])
    check("dedup UK slope IRR", round(float(np.exp(dd_)), 3))

    # =====================================================================
    # 7. Comment 8: Python sandwich reproduction of S6 / FA-S6
    # =====================================================================
    conc_map = {}
    try:
        from lifelines import CoxPHFitter

        def cox_score_residuals(x, t, beta):
            eta = x @ beta
            exp_eta = np.exp(eta)
            order = np.argsort(t, kind="mergesort")
            x_s = x[order]
            e_s = exp_eta[order]
            n, p = x.shape
            cum_r = np.cumsum(e_s)
            cum_x = np.cumsum(x_s * e_s[:, None], axis=0)
            crp = np.concatenate([[0.0], cum_r[:-1]])
            cxp = np.concatenate([np.zeros((1, p)), cum_x[:-1]], axis=0)
            S_r = cum_r[-1] - crp
            S_x = cum_x[-1] - cxp
            xbar = S_x / S_r[:, None]
            w = 1.0 / S_r
            W = np.cumsum(w)
            C = np.cumsum(xbar * w[:, None], axis=0)
            s_s = (x_s - xbar) - e_s[:, None] * (x_s * W[:, None] - C)
            s = np.empty_like(s_s)
            s[order] = s_s
            return s

        def cox_cluster_vcov(frame, cph, exog_cols, strata_col=None,
                              cluster_col="Publisher"):
            x = frame[exog_cols].values.astype(float)
            t = frame["latency_years"].values.astype(float)
            beta = cph.params_.values
            if strata_col is None:
                s = cox_score_residuals(x, t, beta)
            else:
                s = np.zeros_like(x)
                sv = frame[strata_col].values
                for v in np.unique(sv):
                    m = sv == v
                    s[m] = cox_score_residuals(x[m], t[m], beta)
            groups = frame[cluster_col].values
            sg = pd.DataFrame(s, columns=exog_cols).groupby(groups).sum()
            G = len(sg)
            M = (G / (G - 1)) * sg.values.T @ sg.values
            H_inv = np.asarray(cph.variance_matrix_)
            return H_inv @ M @ H_inv, G

        def run_cox_py(frame, exog, strata_col=None):
            keep = [c for c in exog if frame[c].astype(float).std() > 0]
            exog = keep
            fitdf = frame[exog + ["latency_years", "Publisher"] +
                          ([strata_col] if strata_col else [])].copy()
            fitdf["event"] = 1
            cph = CoxPHFitter(penalizer=0.0)
            cols = exog + ["latency_years", "event"] + (
                [strata_col] if strata_col else [])
            cph.fit(fitdf[cols], duration_col="latency_years",
                    event_col="event",
                    strata=[strata_col] if strata_col else None)
            V, G = cox_cluster_vcov(fitdf, cph, exog, strata_col=strata_col)
            return {"_names": list(cph.params_.index),
                    "_b": cph.params_.values, "_V": V,
                    "_conc": float(cph.concordance_index_)}

        def joint_wald_py(fit, block):
            nm = fit["_names"]
            idx = [nm.index(v) for v in block if v in nm]
            b = fit["_b"][idx]
            V = fit["_V"][np.ix_(idx, idx)]
            chi2 = float(b @ np.linalg.pinv(V) @ b)
            return chi2, len(idx)

        S4_EXOG = (COUNTRY_D + ["intl_collab"] + SUBJECT_D + DECADE_D
                   + REASONS + ["log_authors_c", "log_pre_cite_rate"])
        FA6_EXOG = (FCOUNTRY_D + ["intl_collab"] + SUBJECT_D + DECADE_D
                    + REASONS + ["log_authors_c", "log_pre_cite_rate"])
        hb_df = df[df["Journal"].isin(HB)].copy()
        log("Comment 8: Python sandwich S6 (lifelines) ...")
        fit6 = run_cox_py(hb_df, S4_EXOG, strata_col="Journal")
        chi6, _ = joint_wald_py(fit6, COUNTRY_D)
        check("Python S6 joint (lifelines sandwich)", round(chi6, 1))
        log("Comment 8: Python sandwich FA-S6 (lifelines) ...")
        fitfa6 = run_cox_py(hb_df, FA6_EXOG, strata_col="Journal")
        chifa6, _ = joint_wald_py(fitfa6, FCOUNTRY_D)
        check("Python FA-S6 joint (lifelines sandwich)", round(chifa6, 1))

        # ---- Table 2 concordance (lifelines, as printed in the paper) ----
        log("Concordance (lifelines) for the Table 2 sequence ...")
        CONC_SPECS = [
            ("S1 country only", COUNTRY_D + ["intl_collab"]),
            ("S2 + subject, decade",
             COUNTRY_D + ["intl_collab"] + SUBJECT_D + DECADE_D),
            ("S3 + reasons",
             COUNTRY_D + ["intl_collab"] + SUBJECT_D + DECADE_D + REASONS),
            ("S4 + authors, visibility", S4_EXOG),
            ("S5 + publisher-cluster FE", S4_EXOG + PUBC_D),
        ]
        for m, ex in CONC_SPECS:
            f_ = run_cox_py(df, ex)
            conc_map[m] = f_["_conc"]
            log("  concordance %s = %.3f" % (m, conc_map[m]))
        conc_map["S6 within-journal"] = fit6["_conc"]
    except ImportError:
        log("lifelines not installed -> Comment 8 Python reproduction "
            "skipped (R values above remain the validation standard)")

    # =====================================================================
    # 8. Comment 2: augmented (cap-relaxed) design matrix
    # =====================================================================
    log("Comment 2: building cap-relaxed augmented design ...")
    check(">30y retraction records", len(extras_all))
    ex = extras_all[extras_all["oa_cby"] == 1].copy()
    check("OpenAlex-matched >30y records", len(ex))
    aug = pd.concat([df.assign(_src="orig"),
                     ex.assign(_src="extra")], ignore_index=True, sort=False)
    acraw = aug["Country"].fillna("").astype(str)
    aug["country_list"] = acraw.apply(
        lambda s: [x.strip() for x in s.split(";") if x.strip()] if s else [])
    aug["lead_country"] = aug["country_list"].apply(
        lambda l: l[0] if l else "Unknown")
    aug["intl_collab"] = (aug["country_list"].apply(len) >= 2).astype(int)
    aug["china_any"] = aug["country_list"].apply(
        lambda l: int("China" in l))
    aug["country_cat"] = aug["lead_country"].apply(
        lambda c: c if c in COUNTRY_CATS[:-2]
        else ("Unknown" if c == "Unknown" else "Other"))
    aug["fa_country"] = aug["Institution"].apply(parse_first_author_country)
    aug["fa_country_cat"] = aug["fa_country"].apply(
        lambda c: c if c in COUNTRY_CATS[:-2]
        else ("Unknown" if c is None else "Other"))
    aug["log_authors_c"] = (aug["log_authors"].astype(float)
                            - df["log_authors"].astype(float).mean())
    aug_pre_rate = (aug["pre_retraction_citations"]
                    / aug["latency_years"].clip(lower=0.25))
    aug["log_pre_cite_rate"] = np.log1p(aug_pre_rate).clip(WLO, WHI)
    aug["pub_decade_cat"] = aug["pub_decade"].apply(
        lambda d: "pre1990" if d <= 1980 else str(int(d)))

    cy = aug.groupby(["Publisher_Cluster", "retraction_year"]).size().rename(
        "n").reset_index()
    bk = set(map(tuple, cy.loc[cy["n"] >= 200, ["Publisher_Cluster",
                                                "retraction_year"]].values))
    aug["batch_event"] = [int((c, y) in bk) for c, y in
                          zip(aug["Publisher_Cluster"], aug["retraction_year"])]
    py_ = aug.groupby(["Publisher", "retraction_year"]).size().rename(
        "n").reset_index()
    bkr = set(map(tuple, py_.loc[py_["n"] >= 200, ["Publisher",
                                                   "retraction_year"]].values))
    aug["batch_event_raw"] = [int((c, y) in bkr) for c, y in
                              zip(aug["Publisher"], aug["retraction_year"])]

    # dummies: explicit equality with the in-sample category sets
    for c in COUNTRY_CATS:
        if c != "United States":
            aug["cty_" + c.replace(" ", "_")] = (
                aug["country_cat"] == c).astype(float)
            aug["fcty_" + c.replace(" ", "_")] = (
                aug["fa_country_cat"] == c).astype(float)
    for s in ["Health", "Physical", "Social_Humanities"]:
        aug["Subject_" + s] = (aug["subject_group"].str.replace(
            " & ", "_") == s).astype(float)
    for d in DECADE_D:
        aug[d] = (aug["pub_decade_cat"] == d.replace("Decade_", "")).astype(float)
    for pc in PUBC_D:
        aug[pc] = (aug["Publisher_Cluster"] == pc.replace("PubC_", "")).astype(float)

    pub_codes_a = pd.factorize(aug["Publisher"])[0]
    j_codes_a = pd.factorize(aug["Journal"].astype(str))[0]
    cols_a = (["Record ID", "latency_years", "intl_collab", "china_any",
               "log_authors_c", "log_pre_cite_rate", "batch_event",
               "batch_event_raw"]
              + COUNTRY_D + FCOUNTRY_D + SUBJECT_D + DECADE_D + REASONS
              + PUBC_D)
    des2 = aug[cols_a].copy()
    des2["Pub_code"] = pub_codes_a
    des2["J_code"] = j_codes_a
    des2["hb"] = (aug["Journal"].isin(HB)).astype(int)
    des2["event"] = 1
    des2.to_csv(WORK / "cox_design_plus.csv", index=False)
    check("augmented design rows (cap-relaxed)", len(des2))
    check("hb subsample (cap-relaxed)", int(des2["hb"].sum()))

    # =====================================================================
    # 9. R verification runs
    # =====================================================================
    txt_w = run_rscript(R_JOINT_WALD, "r1_joint_wald.R", "r1_joint_wald.log")
    rres = pd.read_csv(WORK / "r_joint_wald_results.csv")

    def joint_of(model):
        r = rres[(rres["model"] == model)
                 & (rres["term"] == "_joint_country_wald")]
        return float(r["hr"].iloc[0])

    def cell_of(model, term, field):
        r = rres[(rres["model"] == model) & (rres["term"] == term)]
        return float(r[field].iloc[0])

    check("S1 joint country Wald (R)", round(joint_of("S1 country only"), 2))
    check("S4 joint country Wald (R)",
          round(joint_of("S4 + authors, visibility"), 2))
    check("S5 joint country Wald (R)",
          round(joint_of("S5 + publisher-cluster FE"), 2))
    check("S6 joint country Wald (R)",
          round(joint_of("S6 within-journal"), 2))
    check("S5b joint country Wald (R)",
          round(joint_of("S5b publisher FE, no visibility"), 2))
    check("S5c joint country Wald (R)",
          round(joint_of("S5c S5 on S6 sample"), 2))
    check("FA-S5 joint country Wald (R)",
          round(joint_of("FA-S5 + publisher FE"), 2))
    check("FA-S6 joint country Wald (R)",
          round(joint_of("FA-S6 within-journal"), 2))
    check("S6 China HR (R, Table 2)",
          round(cell_of("S6 within-journal", "cty_China", "hr"), 3))
    check("S6 China CI lo (R, Table 2)",
          round(cell_of("S6 within-journal", "cty_China", "lo"), 3))
    check("S6 China CI hi (R, Table 2)",
          round(cell_of("S6 within-journal", "cty_China", "hi"), 3))
    check("S5 China HR (R)",
          round(cell_of("S5 + publisher-cluster FE", "cty_China", "hr"), 3))

    txt_z = run_rscript(R_ZPH_WIDTH, "r2_zph_width.R", "r2_zph_width.log")
    z = parse_zph_log(txt_z)
    g = z.get("_globals", [])
    if len(g) >= 4:
        check("zph GLOBAL S4", round(g[0], 1))
        check("zph GLOBAL S5", round(g[1], 1))
        check("zph GLOBAL S6", round(g[2], 1))
        check("zph GLOBAL FA-S6", round(g[3], 1))
    tv = z.get("_tv", [])
    if len(tv) >= 3:
        for (w_, hr_, jt_), lab in zip(
                tv, ["0.5y", "1mo", "1d"]):
            check("TV width %s: tv_log_vis HR" % lab, round(hr_, 4))
            check("TV width %s: country joint" % lab, round(jt_, 2))

    txt_c = run_rscript(R_CAP_RELAXED, "r3_cap_relaxed.R",
                        "r3_cap_relaxed.log")
    c = parse_cap_log(txt_c)
    for s_ in ["S1", "S4", "S5", "S6"]:
        if s_ + "_joint" in c:
            check("cap-relaxed %s joint" % s_, round(c[s_ + "_joint"], 2))
    if "S5_china_hr" in c:
        check("cap-relaxed S5 China HR", round(c["S5_china_hr"], 3))

    # =====================================================================
    # 9b. Paper tables: early visibility (Table S3) + time-varying Cox
    #     (Table S4) from r4; assembly of all manuscript tables; figures
    # =====================================================================
    log("running r4_ev_tv.R (Table S3 / S4 models) ...")
    run_rscript(R_EV_TV, "r4_ev_tv.R", "r4_ev_tv.log")
    evres = pd.read_csv(WORK / "r4_ev_results.csv")
    tvres = pd.read_csv(WORK / "r4_tv_results.csv")

    def _res_of(res_df, model, term, field="hr"):
        r = res_df[(res_df["model"] == model) & (res_df["term"] == term)]
        if not len(r):
            raise KeyError("no row model=%r term=%r" % (model, term))
        return float(r[field].iloc[0])

    def _fmt_p(p):
        if p is None or (isinstance(p, float) and np.isnan(p)):
            return ""
        if p < 0.0005:
            return "<0.001"
        if p < 0.1:
            return "%.3f" % p
        return "%.2f" % p

    def _fmt_row(res_df, model, term):
        r = res_df[(res_df["model"] == model) & (res_df["term"] == term)]
        if not len(r):
            return {}
        rr = r.iloc[0]
        return dict(HR="%.3g" % round(float(rr["hr"]), 3),
                    CI="(%.2f, %.2f)" % (float(rr["lo"]), float(rr["hi"])),
                    P=_fmt_p(float(rr["p"])), N=int(rr["n"]))

    check("Table S3: EV1 HR",
          round(_res_of(evres, "EV1 early 2-y window", "z_early2"), 3))
    check("Table S3: EV1 CI lo",
          round(_res_of(evres, "EV1 early 2-y window", "z_early2", "lo"), 3))
    check("Table S3: EV1 CI hi",
          round(_res_of(evres, "EV1 early 2-y window", "z_early2", "hi"), 3))
    check("Table S3: EV2 HR",
          round(_res_of(evres, "EV2 clean subsample", "z_early2"), 3))
    check("Table S3: EV2 N",
          round(_res_of(evres, "EV2 clean subsample", "z_early2", "n"), 0))
    check("Table S3: EV3 HR",
          round(_res_of(evres, "EV3 early 1-y window", "z_early1"), 3))
    check("Table S3: EV4 HR",
          round(_res_of(evres, "EV4 lifetime rate", "log_pre_cite_rate"), 3))
    check("Table S3: EV5 joint interaction",
          round(_res_of(evres, "EV5 interaction",
                        "_joint_interaction_wald"), 2))
    check("Table S4: TV1 HR",
          round(_res_of(tvres, "TV1 time-varying", "tv_log_vis"), 3))
    check("Table S4: TV1 CI lo",
          round(_res_of(tvres, "TV1 time-varying", "tv_log_vis", "lo"), 3))
    check("Table S4: TV1 CI hi",
          round(_res_of(tvres, "TV1 time-varying", "tv_log_vis", "hi"), 3))
    check("Table S4: TV1 joint country",
          round(_res_of(tvres, "TV1 time-varying", "_joint_country_wald"), 2))
    check("Table S4: TV1 concordance",
          round(_res_of(tvres, "TV1 time-varying", "tv_log_vis",
                        "concordance"), 3))
    check("Table S4: TV2 Japan x tv HR",
          round(_res_of(tvres, "TV2 interactions", "cty_Japan__x__tv"), 3))
    check("Table S4: TV2 Unknown x tv HR",
          round(_res_of(tvres, "TV2 interactions", "cty_Unknown__x__tv"), 3))
    check("Table S4: TV2 joint interaction",
          round(_res_of(tvres, "TV2 interactions",
                        "_joint_interaction_wald"), 2))
    check("Table S4: TV4 static rate HR",
          round(_res_of(tvres, "TV4 static rate", "log_pre_cite_rate_w"), 3))

    # checks for the models added to r1 (V variants and D models)
    check("Table S2: V1 joint", round(joint_of("V1 excl. batch events"), 2))
    check("Table S2: V1 China HR",
          round(cell_of("V1 excl. batch events", "cty_China", "hr"), 3))
    check("Table S2: V1b joint",
          round(joint_of("V1b excl. batch (imprint-year)"), 2))
    check("Table S2: V1b China HR",
          round(cell_of("V1b excl. batch (imprint-year)", "cty_China", "hr"), 3))
    check("Table S2: V2 joint", round(joint_of("V2 excl. paper mill"), 2))
    check("Table S2: V2 Japan HR",
          round(cell_of("V2 excl. paper mill", "cty_Japan", "hr"), 3))
    check("Table S2: V3 joint",
          round(joint_of("V3 cohort pub<=2016 (10y)"), 2))
    check("Table S2: V3 China HR",
          round(cell_of("V3 cohort pub<=2016 (10y)", "cty_China", "hr"), 3))
    check("Table S2: V3 N",
          round(float(rres[(rres["model"] == "V3 cohort pub<=2016 (10y)")
                           & (rres["term"] == "cty_China")]["n"].iloc[0]), 0))
    check("Table S2: V4 joint",
          round(joint_of("V4 cohort pub<=2021 (5y)"), 2))
    check("Table S2: V4 N",
          round(float(rres[(rres["model"] == "V4 cohort pub<=2021 (5y)")
                           & (rres["term"] == "cty_China")]["n"].iloc[0]), 0))
    check("Table S2: V5 joint", round(joint_of("V5 international only"), 2))
    check("Table S2: V5 China-any HR",
          round(cell_of("V5 international only", "china_any", "hr"), 3))
    check("Table S2: V5 N",
          round(float(rres[(rres["model"] == "V5 international only")
                           & (rres["term"] == "china_any")]["n"].iloc[0]), 0))
    check("Table S2: V5b China-any HR",
          round(cell_of("V5b China-any replaces countries", "china_any",
                        "hr"), 3))
    check("Table S11: D1 joint",
          round(joint_of("D1 S1, one record per DOI"), 2))
    check("Table S11: D2 joint",
          round(joint_of("D2 S2, one record per DOI"), 2))
    check("Table S11: D5 joint",
          round(joint_of("D5 S5, one record per DOI"), 2))
    check("Table S11: D6 joint",
          round(joint_of("D6 S6 within-journal, one per DOI"), 2))
    check("Table S11: D5c joint (DOI clustered)",
          round(joint_of("D5c S5, DOI-clustered var"), 2))
    check("Table S11: D5c China HR",
          round(cell_of("D5c S5, DOI-clustered var", "cty_China", "hr"), 3))
    check("Table 2: S1 China HR",
          round(cell_of("S1 country only", "cty_China", "hr"), 3))
    check("Table 2: S1 Japan HR",
          round(cell_of("S1 country only", "cty_Japan", "hr"), 3))
    check("Table 2: S2 China HR",
          round(cell_of("S2 + subject, decade", "cty_China", "hr"), 3))
    check("Table 2: S2 Japan HR",
          round(cell_of("S2 + subject, decade", "cty_Japan", "hr"), 3))
    check("Table 2: S3 China HR",
          round(cell_of("S3 + reasons", "cty_China", "hr"), 3))
    check("Table 2: S4 China HR",
          round(cell_of("S4 + authors, visibility", "cty_China", "hr"), 3))
    # concordance: lifelines values as printed in the paper (the R
    # concordance of S1 differs because tied linear predictors are handled
    # differently; S5 agrees to two decimals under both)
    if conc_map:
        check("Concordance S1", round(conc_map["S1 country only"], 3))
        check("Concordance S5",
              round(conc_map["S5 + publisher-cluster FE"], 3))
    else:
        check("Concordance S1",
              round(cell_of("S1 country only", "_concordance", "hr"), 3))
        check("Concordance S5",
              round(cell_of("S5 + publisher-cluster FE", "_concordance",
                            "hr"), 3))
    check("Table S7: S4b China HR",
          round(cell_of("S4b authors, no visibility", "cty_China", "hr"), 3))
    check("Table S7: S5b China HR",
          round(cell_of("S5b publisher FE, no visibility", "cty_China",
                        "hr"), 3))
    check("Table S7: S4b joint country Wald",
          round(joint_of("S4b authors, no visibility"), 2))
    check("Table S10: FA-S1 China HR",
          round(cell_of("FA-S1 first-author country", "fcty_China", "hr"), 3))
    check("Table S10: FA-S1 joint",
          round(joint_of("FA-S1 first-author country"), 2))

    # ------------------------------------------------------------------
    # assemble the manuscript coefficient tables from the R results
    # ------------------------------------------------------------------
    log("assembling manuscript tables ...")
    CTRY_ROWS = [("cty_China", "China"), ("cty_India", "India"),
                 ("cty_Iran", "Iran"), ("cty_Japan", "Japan"),
                 ("cty_South_Korea", "South Korea"),
                 ("cty_United_Kingdom", "United Kingdom"),
                 ("cty_Germany", "Germany"), ("cty_Other", "Other countries"),
                 ("cty_Unknown", "Unknown")]
    FCTRY_ROWS = [(t.replace("cty_", "fcty_"), lab)
                  for t, lab in CTRY_ROWS]

    def _cell(res_df, model, term):
        r = res_df[(res_df["model"] == model) & (res_df["term"] == term)]
        if not len(r):
            return ""
        rr = r.iloc[0]
        return "%.2f (%.2f, %.2f)" % (rr["hr"], rr["lo"], rr["hi"])

    def _joint_cell(res_df, model):
        r = res_df[(res_df["model"] == model)
                   & (res_df["term"] == "_joint_country_wald")]
        if not len(r):
            return ""
        rr = r.iloc[0]
        p = rr["hi"]
        ptxt = "<0.001" if p < 0.0005 else ("%.3f" % p)
        return "%.1f (%s)" % (rr["hr"], ptxt)

    def _n_of(res_df, model):
        r = res_df[(res_df["model"] == model)]
        return int(r["n"].iloc[0]) if len(r) else 0

    def _conc_of(res_df, model):
        r = res_df[(res_df["model"] == model)
                   & (res_df["term"] == "_concordance")]
        return round(float(r["hr"].iloc[0]), 3) if len(r) else ""

    def _country_table(models, rows=CTRY_ROWS, extra_terms=()):
        tbl = {}
        for term, label in rows + extra_terms:
            tbl[label] = [_cell(rres, m, term) for m in models]
        tbl["Joint country test (chi-squared, P)"] = [
            _joint_cell(rres, m) for m in models]
        tbl["N"] = [_n_of(rres, m) for m in models]
        tbl["Concordance"] = [_conc_of(rres, m) for m in models]
        return pd.DataFrame(tbl, index=models).T

    T2_MODELS = ["S1 country only", "S2 + subject, decade", "S3 + reasons",
                 "S4 + authors, visibility", "S5 + publisher-cluster FE",
                 "S6 within-journal"]
    t2 = _country_table(T2_MODELS,
                        extra_terms=[("intl_collab",
                                      "International collaboration")])
    for m in T2_MODELS:
        if conc_map.get(m):
            t2.loc["Concordance", m] = round(conc_map[m], 3)
    t2.to_csv(WORK / "table2_sequential_cox.csv")

    S2_MODELS = ["V1 excl. batch events", "V2 excl. paper mill",
                 "V3 cohort pub<=2016 (10y)", "V4 cohort pub<=2021 (5y)",
                 "V5 international only", "V1b excl. batch (imprint-year)"]
    ts2 = _country_table(
        S2_MODELS,
        extra_terms=[("intl_collab", "International collaboration"),
                     ("china_any", "China, any author position"),
                     ("log_pre_cite_rate",
                      "log(pre-retraction citation rate)")])
    LABEL2TERM = {lab: t for t, lab in CTRY_ROWS}
    LABEL2TERM.update({"International collaboration": "intl_collab",
                       "China, any author position": "china_any",
                       "log(pre-retraction citation rate)":
                           "log_pre_cite_rate"})

    def _column_for(model, frame, terms_allowed):
        vals = []
        for idx in frame.index:
            t = LABEL2TERM.get(idx)
            if t is not None and t in terms_allowed:
                vals.append(_cell(rres, model, t))
            elif idx.startswith("Joint"):
                vals.append(_joint_cell(rres, model))
            elif idx == "N":
                vals.append(_n_of(rres, model))
            elif idx == "Concordance":
                vals.append(_conc_of(rres, model))
            else:
                vals.append("")
        return vals

    # V5b column: no country block, only china_any and the rate term
    ts2["V5b China-any only"] = _column_for(
        "V5b China-any replaces countries", ts2,
        ("china_any", "log_pre_cite_rate"))
    ts2.loc["Joint country test (chi-squared, P)", "V5b China-any only"] = "n/a"
    ts2.to_csv(WORK / "table_s2_variants.csv")

    S6_MODELS = ["V5 international only"]
    ts6 = _country_table(
        S6_MODELS,
        extra_terms=[("china_any", "China, any author position"),
                     ("log_pre_cite_rate",
                      "log(pre-retraction citation rate)")])
    ts6.to_csv(WORK / "table_s6_intl_collab.csv")

    S7_MODELS = ["S4b authors, no visibility",
                 "S5b publisher FE, no visibility", "S5c S5 on S6 sample"]
    ts7 = _country_table(
        S7_MODELS,
        extra_terms=[("intl_collab", "International collaboration"),
                     ("log_pre_cite_rate",
                      "log(pre-retraction citation rate)")])
    ts7.to_csv(WORK / "table_s7_spec_checks.csv")

    S10_MODELS = ["FA-S1 first-author country", "FA-S2 + subject, decade",
                  "FA-S5 + publisher FE", "FA-S6 within-journal"]
    ts10 = _country_table(
        S10_MODELS, rows=FCTRY_ROWS,
        extra_terms=[("intl_collab", "International collaboration")])
    ts10.to_csv(WORK / "table_s10_first_author.csv")

    S11_MODELS = ["D1 S1, one record per DOI", "D2 S2, one record per DOI",
                  "D5 S5, one record per DOI",
                  "D6 S6 within-journal, one per DOI"]
    ts11 = _country_table(
        S11_MODELS,
        extra_terms=[("intl_collab", "International collaboration")])
    ts11["D5c S5, DOI-clustered var"] = _column_for(
        "D5c S5, DOI-clustered var", ts11,
        tuple(LABEL2TERM.get(idx) for idx in ts11.index
              if idx in LABEL2TERM))
    ts11.to_csv(WORK / "table_s11_dedup.csv")

    # Table S3 (early visibility, EV rows)
    ts3 = pd.DataFrame([
        dict(Specification="EV1 early 2-y window",
             Variable="Early visibility, 2-y window (z)",
             **_fmt_row(evres, "EV1 early 2-y window", "z_early2")),
        dict(Specification="EV2 clean subsample",
             Variable="Early visibility, 2-y window (z)",
             **_fmt_row(evres, "EV2 clean subsample", "z_early2")),
        dict(Specification="EV3 early 1-y window",
             Variable="Early visibility, 1-y window (z)",
             **_fmt_row(evres, "EV3 early 1-y window", "z_early1")),
        dict(Specification="EV4 lifetime rate",
             Variable="log(pre-retraction citation rate)",
             **_fmt_row(evres, "EV4 lifetime rate", "log_pre_cite_rate")),
    ])
    EV5_LABELS = {"cty_China__x__z_early2": "China x early visibility",
                  "cty_India__x__z_early2": "India x early visibility",
                  "cty_Iran__x__z_early2": "Iran x early visibility",
                  "cty_Japan__x__z_early2": "Japan x early visibility",
                  "cty_South_Korea__x__z_early2":
                      "South Korea x early visibility",
                  "cty_United_Kingdom__x__z_early2":
                      "United Kingdom x early visibility",
                  "cty_Germany__x__z_early2": "Germany x early visibility",
                  "cty_Other__x__z_early2":
                      "Other countries x early visibility",
                  "cty_Unknown__x__z_early2": "Unknown x early visibility",
                  "intl_collab__x__z_early2": "intl_collab__x__z_early2"}
    for t, lab in EV5_LABELS.items():
        r = evres[(evres["model"] == "EV5 interaction")
                  & (evres["term"] == t)]
        if len(r):
            ts3 = pd.concat([ts3, pd.DataFrame([
                dict(Specification="EV5 interaction", Variable=lab,
                     **_fmt_row(evres, "EV5 interaction", t))])],
                ignore_index=True)
    r5j = evres[(evres["model"] == "EV5 interaction")
                & (evres["term"] == "_joint_interaction_wald")]
    if len(r5j):
        ts3 = pd.concat([ts3, pd.DataFrame([dict(
            Specification="EV5 interaction",
            Variable="Joint interaction test",
            HR="%.1f" % r5j["hr"].iloc[0],
            CI="df = %d" % int(r5j["lo"].iloc[0]),
            P="%.2f" % r5j["p"].iloc[0],
            N=int(r5j["n"].iloc[0]))])], ignore_index=True)
    ts3.to_csv(WORK / "table_s3_early_visibility.csv", index=False)

    # Table S4 (time-varying Cox)
    ts4 = pd.DataFrame([
        dict(Model="TV1 time-varying", Term="Time-varying log(1 + citations)",
             **_fmt_row(tvres, "TV1 time-varying", "tv_log_vis")),
        dict(Model="TV1 time-varying", Term="Joint country test",
             HR="%.1f" % _res_of(tvres, "TV1 time-varying",
                                 "_joint_country_wald"),
             CI="df = %d" % int(_res_of(tvres, "TV1 time-varying",
                                        "_joint_country_wald", "lo")),
             P="%.3g" % _res_of(tvres, "TV1 time-varying",
                                "_joint_country_wald", "hi"),
             Intervals=181440),
    ])
    TV2_LABELS = {k.replace("__x__z_early2", "__x__tv"):
                  v.replace("early visibility", "time-varying visibility")
                  for k, v in EV5_LABELS.items()}
    for t, lab in TV2_LABELS.items():
        r = tvres[(tvres["model"] == "TV2 interactions") & (tvres["term"] == t)]
        if len(r):
            ts4 = pd.concat([ts4, pd.DataFrame([
                dict(Model="TV2 interactions", Term=lab,
                     **_fmt_row(tvres, "TV2 interactions", t))])],
                ignore_index=True)
    r2j = tvres[(tvres["model"] == "TV2 interactions")
                & (tvres["term"] == "_joint_interaction_wald")]
    if len(r2j):
        ts4 = pd.concat([ts4, pd.DataFrame([dict(
            Model="TV2 interactions", Term="Joint interaction test",
            HR="%.1f" % r2j["hr"].iloc[0],
            CI="df = %d" % int(r2j["lo"].iloc[0]),
            P="%.3g" % r2j["p"].iloc[0])])], ignore_index=True)
    ts4 = pd.concat([ts4, pd.DataFrame([dict(
        Model="TV4 static rate",
        Term="log(pre-retraction citation rate), winsorized",
        **_fmt_row(tvres, "TV4 static rate", "log_pre_cite_rate_w"))])],
        ignore_index=True)
    ts4.to_csv(WORK / "table_s4_tv_validation.csv", index=False)

    # Table S8 (joint test verification summary incl. cap-relaxed rows)
    s8_models = T2_MODELS + ["S5b publisher FE, no visibility",
                             "S5c S5 on S6 sample",
                             "V1b excl. batch (imprint-year)",
                             "FA-S1 first-author country",
                             "FA-S2 + subject, decade",
                             "FA-S5 + publisher FE", "FA-S6 within-journal"]
    s8rows = []
    for m in s8_models:
        s8rows.append(dict(
            Model=m, N=_n_of(rres, m),
            China=_cell(rres, m, "cty_China") if "S6" in m or "FA" in m
            or "S5c" in m else _cell(rres, m, "cty_China"),
            Japan=_cell(rres, m, "cty_Japan"),
            Joint=_joint_cell(rres, m)))
    for s_ in ["S1", "S4", "S5", "S6"]:
        if s_ + "_joint" in c:
            s8rows.append(dict(Model="%s cap relaxed (>30 y)" % s_,
                               N=60140 if s_ != "S6" else 42260,
                               China="", Japan="",
                               Joint="%.1f" % c[s_ + "_joint"]))
    pd.DataFrame(s8rows).to_csv(WORK / "table_s8_joint_verification.csv",
                                index=False)

    # rename the NB outputs to the manuscript table names
    for src, dst in [("nb_corrected_full.csv", "table_s5_nb_models.csv"),
                     ("nb_slopes_corrected.csv",
                      "table_s9_country_slopes.csv")]:
        if (WORK / src).exists():
            pd.read_csv(WORK / src).to_csv(WORK / dst, index=False)
    log("manuscript tables assembled")

    # ------------------------------------------------------------------
    # figures (Nature style: white background, minimal ink)
    # ------------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        OKABE = {"China": "#D55E00", "India": "#E69F00",
                 "United States": "#0072B2", "Iran": "#009E73",
                 "Japan": "#CC79A7", "Egypt": "#56B4E9",
                 "South Korea": "#F0E442", "United Kingdom": "#004488",
                 "Germany": "#66CCEE", "Other": "#999999"}

        def _style(ax):
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(length=3)

        # ---- Fig. 1: cross-national landscape --------------------------
        fig, (axa, axb) = plt.subplots(1, 2, figsize=(10, 4.2))
        for g in ["China", "India", "United States", "Iran", "Japan",
                  "Egypt"]:
            sub = df[df["lead_country"] == g]
            cnt = sub.groupby("retraction_year").size()
            cnt = cnt[(cnt.index >= 2000)]
            axa.plot(cnt.index, cnt.values, marker="o", ms=2.5, lw=1.2,
                     color=OKABE.get(g, "#666666"), label=g)
        axa.set_yscale("log")
        axa.set_xlabel("Retraction year")
        axa.set_ylabel("Annual retractions (log scale)")
        axa.legend(frameon=False, fontsize=8, ncol=2)
        _style(axa)

        FIG1_GROUPS = ["China", "United States", "India", "Iran", "Japan",
                       "South Korea", "United Kingdom", "Germany", "Egypt",
                       "Australia", "Canada"]
        meds, iqrs, labs = [], [], []
        for g in FIG1_GROUPS:
            sub = df[df["lead_country"] == g]["latency_years"]
            meds.append(sub.median())
            iqrs.append((sub.quantile(0.25), sub.quantile(0.75)))
            labs.append(g)
        order = sorted(range(len(meds)), key=lambda i: meds[i])
        y = range(len(order))
        axb.barh(y, [meds[i] for i in order], color="#4477AA",
                 height=0.6, zorder=2)
        axb.errorbar([meds[i] for i in order], list(y),
                     xerr=[[meds[i] - iqrs[i][0] for i in order],
                           [iqrs[i][1] - meds[i] for i in order]],
                     fmt="none", ecolor="#777777", lw=0.8, zorder=3)
        axb.set_yticks(list(y))
        axb.set_yticklabels([labs[i] for i in order], fontsize=8)
        axb.axvline(df["latency_years"].median(), ls="--", lw=0.8,
                    color="#CC3311")
        axb.set_xlabel("Median retraction latency (years), IQR bars")
        _style(axb)
        fig.suptitle("")
        fig.tight_layout()
        fig.savefig(WORK / "fig1_cross_national_landscape.png", dpi=300)
        fig.savefig(WORK / "fig1_cross_national_landscape.pdf")
        plt.close(fig)

        # ---- Fig. 2: country HR attenuation ----------------------------
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        xs = np.arange(1, 7)
        for term, lab in CTRY_ROWS[:-1]:
            hrs, los, his = [], [], []
            for m in T2_MODELS:
                r = rres[(rres["model"] == m) & (rres["term"] == term)]
                hrs.append(r["hr"].iloc[0]); los.append(r["lo"].iloc[0])
                his.append(r["hi"].iloc[0])
            col = OKABE.get(lab, "#666666")
            ax.plot(xs, hrs, marker="o", ms=3.5, lw=1.3, color=col,
                    label=lab)
            ax.fill_between(xs, los, his, color=col, alpha=0.12, lw=0)
        ax.axhline(1.0, ls="--", lw=0.8, color="#333333")
        ax.set_yscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels(["S1\ncountry", "S2\n+ composition",
                            "S3\n+ reasons", "S4\n+ authors",
                            "S5\n+ publisher FE", "S6\nwithin journal"],
                           fontsize=8)
        ax.set_ylabel("Hazard ratio vs United States (log scale)")
        ax.legend(frameon=False, fontsize=8, ncol=2)
        _style(ax)
        fig.tight_layout()
        fig.savefig(WORK / "fig2_country_hr_attenuation.png", dpi=300)
        fig.savefig(WORK / "fig2_country_hr_attenuation.pdf")
        plt.close(fig)

        # ---- Fig. 3: early visibility and the measurement artifact ----
        fig, (axa, axb) = plt.subplots(1, 2, figsize=(10, 4.2))
        ev_specs = [("EV1\nfirst 2 y", "EV1 early 2-y window", "z_early2"),
                    ("EV3\nfirst 1 y", "EV3 early 1-y window", "z_early1"),
                    ("EV2\nclean subsample", "EV2 clean subsample",
                     "z_early2"),
                    ("EV4\nlifetime rate", "EV4 lifetime rate",
                     "log_pre_cite_rate")]
        ypos = np.arange(len(ev_specs))[::-1]
        for (lab, m, t), y0 in zip(ev_specs, ypos):
            r = evres[(evres["model"] == m) & (evres["term"] == t)].iloc[0]
            col = "#999999" if "EV4" in lab else "#0072B2"
            axa.errorbar(r["hr"], y0, xerr=[[r["hr"] - r["lo"]],
                                            [r["hi"] - r["hr"]]],
                         fmt="o", ms=5, color=col, lw=1.2, capsize=3)
        axa.axvline(1.0, ls="--", lw=0.8, color="#333333")
        axa.set_xscale("log")
        axa.set_yticks(ypos)
        axa.set_yticklabels([l for l, _, _ in ev_specs], fontsize=8)
        axa.set_xlabel("Hazard ratio for visibility per SD (log scale)")
        _style(axa)

        int_terms = list(EV5_LABELS.keys())
        yb = np.arange(len(int_terms))[::-1]
        for t, y0 in zip(int_terms, yb):
            r = evres[(evres["model"] == "EV5 interaction")
                      & (evres["term"] == t)]
            if not len(r):
                continue
            r = r.iloc[0]
            axb.errorbar(r["hr"], y0, xerr=[[r["hr"] - r["lo"]],
                                             [r["hi"] - r["hr"]]],
                         fmt="s", ms=4, color="#D55E00", lw=1.1, capsize=3)
        axb.axvline(1.0, ls="--", lw=0.8, color="#333333")
        axb.set_xscale("log")
        axb.set_yticks(yb)
        axb.set_yticklabels(
            [EV5_LABELS[t].replace(" x early visibility", "")
             for t in int_terms], fontsize=8)
        axb.set_xlabel("Country x visibility interaction HR (log scale)")
        jv = _res_of(evres, "EV5 interaction", "_joint_interaction_wald")
        jp = _res_of(evres, "EV5 interaction", "_joint_interaction_wald", "p")
        axb.set_title("joint Wald %.1f, 10 df, P = %.2f" % (jv, jp),
                      fontsize=9)
        _style(axb)
        fig.tight_layout()
        fig.savefig(WORK / "fig3_early_visibility.png", dpi=300)
        fig.savefig(WORK / "fig3_early_visibility.pdf")
        plt.close(fig)

        # ---- Fig. S1: robustness and mediation -------------------------
        fig, (axa, axb) = plt.subplots(1, 2, figsize=(10, 4.2))
        s4_rows = CTRY_ROWS[:-1]
        ya = np.arange(len(s4_rows))[::-1]
        for (t, lab), y0 in zip(s4_rows, ya):
            r1_ = rres[(rres["model"] == "S4 + authors, visibility")
                       & (rres["term"] == t)].iloc[0]
            axa.errorbar(r1_["hr"], y0 + 0.15,
                         xerr=[[r1_["hr"] - r1_["lo"]],
                               [r1_["hi"] - r1_["hr"]]],
                         fmt="o", ms=5, color="#0072B2", lw=1.2, capsize=3)
            r2_ = rres[(rres["model"] == "V1 excl. batch events")
                       & (rres["term"] == t)]
            if len(r2_):
                r2_ = r2_.iloc[0]
                axa.errorbar(r2_["hr"], y0 - 0.15,
                             xerr=[[r2_["hr"] - r2_["lo"]],
                                   [r2_["hi"] - r2_["hr"]]],
                             fmt="s", ms=5, color="#D55E00", lw=1.2,
                             capsize=3)
        axa.axvline(1.0, ls="--", lw=0.8, color="#333333")
        axa.set_xscale("log")
        axa.set_yticks(ya)
        axa.set_yticklabels([lab for _, lab in s4_rows], fontsize=8)
        axa.set_xlabel("Hazard ratio (log scale); circles S4, squares V1")
        _style(axa)

        nb_specs = [("NB1\nlatency only", "NB1 total"),
                    ("NB2\n+ composition", "NB2 + composition"),
                    ("NB3\n+ visibility", "NB3 + visibility")]
        nb = pd.read_csv(WORK / "nb_corrected_full.csv")
        yb2 = np.arange(len(nb_specs))[::-1]
        for (lab, mod), y0 in zip(nb_specs, yb2):
            r = nb[(nb["Model"] == mod) & (nb["Variable"] == "latency_years")]
            if not len(r):
                continue
            r = r.iloc[0]
            axb.errorbar(r["IRR"], y0, xerr=[[r["IRR"] - r["lo"]],
                                              [r["hi"] - r["IRR"]]],
                         fmt="o", ms=5, color="#009E73", lw=1.2, capsize=3)
        axb.axvline(1.0, ls="--", lw=0.8, color="#333333")
        axb.set_xscale("log")
        axb.set_yticks(yb2)
        axb.set_yticklabels([l for l, _ in nb_specs], fontsize=8)
        axb.set_xlabel("Latency incidence-rate ratio (log scale)")
        _style(axb)
        fig.tight_layout()
        fig.savefig(WORK / "figS1_robustness_mediation.png", dpi=300)
        fig.savefig(WORK / "figS1_robustness_mediation.pdf")
        plt.close(fig)
        log("figures written: fig1, fig2, fig3, figS1 (PNG 300dpi + PDF)")
    except ImportError:
        log("matplotlib not installed -> figures skipped")

    # =====================================================================
    # 10. Verification summary
    # =====================================================================
    n_pass = 0
    n_fail = 0
    print("\n" + "=" * 78)
    print("VERIFICATION SUMMARY  (expected values from the revised manuscript)")
    print("=" * 78)
    rows = []
    for lab, exp, tol in EXPECTED:
        act = ACTUAL.get(lab)
        if act is None:
            status = "MISSING"
            n_fail += 1
        else:
            okk = abs(float(act) - float(exp)) <= tol
            status = "PASS" if okk else "FAIL"
            n_pass += int(okk)
            n_fail += int(not okk)
        rows.append(dict(check=lab, expected=exp, actual=act,
                         tolerance=tol, status=status))
        print("  [%s] %-44s expected=%-12s actual=%s"
              % (status, lab, exp, act))
    pd.DataFrame(rows).to_csv(WORK / "verification_summary.csv", index=False)
    print("-" * 78)
    print("  %d PASS / %d FAIL   ->  %s"
          % (n_pass, n_fail, WORK / "verification_summary.csv"))
    print("  All outputs in: %s" % WORK)
    print("=" * 78)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-master", action="store_true",
                    help="rebuild osf_master_data.csv from the raw sources "
                         "(authors only; raw data are not redistributed)")
    args = ap.parse_args()
    if args.build_master:
        build_master()
    else:
        if not MASTER.exists():
            sys.exit("osf_master_data.csv not found next to run_all.py")
        sys.exit(main())
