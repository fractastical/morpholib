"""Regression tests for Project Delphi ontology 2.0 migration (morpholib#23).

Verifies that the remaining MorphoEval nanopub builders emit ontology 2.0 terms:
- prov:wasAttributedTo -> prov:SoftwareAgent -> delphi:usesModel -> delphi:LanguageModel
- prov:wasDerivedFrom on claims
and emit none of the deprecated 1.x terms (delphi:assessedBy, delphi:Model,
delphi:derivedFromPaper, delphi:Paper).
"""
from __future__ import annotations

import sys
from pathlib import Path

from rdflib import Dataset, Namespace
from rdflib.namespace import DCTERMS, PROV, RDF

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "morphoeval"))

import build_turing_open_problems as btop  # noqa: E402
import build_turing_panel_delphi as btpd  # noqa: E402

DELPHI = Namespace("https://w3id.org/delphi/ontology/")
DEPRECATED = {
    DELPHI.assessedBy,
    DELPHI.Model,
    DELPHI.derivedFromPaper,
    DELPHI.Paper,
}


def _assert_ontology_2_dataset(trig_text: str) -> Dataset:
    ds = Dataset()
    ds.parse(data=trig_text, format="trig")
    all_terms = set()
    for s, p, o, _g in ds.quads((None, None, None, None)):
        all_terms.update((s, p, o))
    found_deprecated = DEPRECATED & all_terms
    assert not found_deprecated, f"Deprecated 1.x terms found: {found_deprecated}"

    asrt = next(g for g in ds.graphs() if str(g.identifier).endswith("assertion"))
    assessments = set(asrt.subjects(RDF.type, DELPHI.LLMClaimAssessment)) | set(
        asrt.subjects(RDF.type, DELPHI.BayesianAssessment)
    )
    assert assessments, "Expected at least one assessment in assertion graph"
    for a in assessments:
        agents = list(asrt.objects(a, PROV.wasAttributedTo))
        assert agents, f"Assessment {a} missing prov:wasAttributedTo"
        for ag in agents:
            assert (ag, RDF.type, PROV.SoftwareAgent) in asrt, f"{ag} is not prov:SoftwareAgent"

    models = list(asrt.subjects(RDF.type, DELPHI.LanguageModel))
    assert models, "Expected at least one delphi:LanguageModel"
    for m in models:
        assert list(asrt.objects(m, DCTERMS.identifier)), f"{m} missing dct:identifier"
        linked_agents = list(asrt.subjects(DELPHI.usesModel, m))
        assert linked_agents, f"LanguageModel {m} not linked by any agent via delphi:usesModel"
        for ag in linked_agents:
            assert (ag, RDF.type, PROV.SoftwareAgent) in asrt
            assert list(asrt.objects(ag, PROV.actedOnBehalfOf)), f"{ag} missing prov:actedOnBehalfOf"

    claims = list(asrt.subjects(RDF.type, DELPHI.Claim))
    assert claims, "Expected a delphi:Claim"
    for c in claims:
        assert list(asrt.objects(c, PROV.wasDerivedFrom)), f"Claim {c} missing prov:wasDerivedFrom"
    return ds


def test_build_turing_open_problems_emits_ontology_2():
    assessed = btop.assess(btop.PROBLEMS[0])
    trig = btop.build_nanopub(assessed)
    _assert_ontology_2_dataset(trig)


def test_build_turing_panel_delphi_emits_ontology_2():
    p = btop.assess(btop.PROBLEMS[0])
    row = {
        "id": p["id"],
        "slug": p["slug"],
        "title": p["title"],
        "packet_correction": None,
        "pooled": {
            "method": "log-odds mean across 3 assessors",
            "prior_percent": 50.0,
            "net_db": 2.0,
            "bayes_factor": 1.5849,
            "posterior_percent": 61.31,
            "panel_range_percent": [55.0, 68.0],
            "classification": "possible_pathway",
        },
        "resolvability_panel": {
            "mean": float(p["resolvability"]),
            "range": [p["resolvability"], p["resolvability"]],
            "band": p["band"],
            "factor_means": {k: float(v["score"]) for k, v in p["factors"].items()},
        },
        "assessors": {
            "claude-fable-5-1": {
                "label": "Claude Fable 5.1",
                "provider": "Anthropic",
                "resolvability": p["resolvability"],
                "band_detail": p["band_detail"],
                "factors": p["factors"],
                "for_db": 4.0,
                "against_db": -2.0,
                "net_db": 2.0,
                "posterior_percent": 61.31,
                "confidence": 0.7,
                "verdict": "PLAUSIBLE",
                "note": "",
                "evidence_for": [{"db": 4.0, "text": "test supporting item"}],
                "evidence_against": [{"db": -2.0, "text": "test opposing item"}],
            }
        },
    }
    trig = btpd.build_nanopub(row, {})
    _assert_ontology_2_dataset(trig)
