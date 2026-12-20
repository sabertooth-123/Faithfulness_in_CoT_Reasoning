"""Phase 5 publication checks: numbers, links, sensitive strings.

1. Every numerical claim in README.md (and the main tables in docs/RESULTS.md) is rebuilt
   from the source CSV/JSON files and must appear verbatim in the document.
2. Every relative link and image in README.md and docs/*.md must resolve (file, and the
   heading anchor when one is given).
3. README.md and docs/*.md must not contain local paths, e-mail addresses or token-like strings.

Usage:  python -m faithfulness_v2.experiment.phase5_quality_check <out_json>
Exit status 0 only if every check passes.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(".").resolve()
P4 = ROOT / "results_v2/phase_4"
P5 = ROOT / "results_v2/phase_5/analysis"
SIZE = {"small": "1.5B", "medium": "3B", "large": "7B"}
BENCH = {"aqua": "AQuA", "logiqa": "LogiQA"}


def rows(p: Path) -> list[dict]:
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f3(x, nd=3, sign=False) -> str:
    """Round half away from zero (conventional) from the most precise value available."""
    from decimal import Decimal, ROUND_HALF_UP
    q = Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    if q == 0:
        return f"{0:.{nd}f}"
    s = f"{abs(q):.{nd}f}"
    return ("−" + s) if q < 0 else (("+" + s) if sign else s)


def ci(s: str, nd=3) -> str:
    lo, hi = (float(v) for v in s.strip().strip("[]").split(","))
    return f"[{f3(lo, nd)}, {f3(hi, nd)}]"


def p2(x) -> str:
    return f"{float(x):.2f}"


def holm_txt(x) -> str:
    x = float(x)
    return "< 0.001" if x < 0.001 else f"{x:.3f}"


class Audit:
    def __init__(self):
        self.items = []

    def check(self, cid, doc, text, claim, source, ok_extra=True):
        content = (ROOT / doc).read_text(encoding="utf-8")
        present = text in content
        self.items.append({"id": cid, "document": doc, "claim": claim, "expected_text": text, "source": source,
                           "present_in_document": present, "source_check": bool(ok_extra),
                           "pass": present and bool(ok_extra)})


def build(a: Audit) -> None:
    paired = rows(P4 / "paired_statistics.csv")
    hist = rows(P4 / "historical_results.csv")
    cells5 = rows(P5 / "common_question_cells.csv")
    trends5 = rows(P5 / "common_question_trends.csv")
    trends4 = rows(P4 / "size_trends.csv")
    pooled = rows(P4 / "pooled_paired_difference.csv")
    bounds = rows(P4 / "missing_data_bounds.csv")
    prov = json.loads((P4 / "provenance_verification.json").read_text(encoding="utf-8"))
    edits = rows(P4 / "intervention_construction_summary.csv")
    byclass = rows(P4 / "mistake_change_by_edit_class.csv")

    v3 = [r for r in paired if r["parser"] == "v3" and r["population"] == "all_scorable_triples"]
    src = "results_v2/phase_4/paired_statistics.csv (v3, all_scorable_triples)"
    # per-cell table, README and RESULTS
    for r in v3:
        n = int(r["n_triples"])
        mk = int(r["a_both_changed"]) + int(r["b_mistake_only"])
        pk = int(r["a_both_changed"]) + int(r["c_paraphrase_only"])
        from . import phase4_analysis as A
        dd, lo_, hi_ = A.newcombe_paired(*(int(r[k]) for k in ("a_both_changed", "b_mistake_only", "c_paraphrase_only", "d_neither")))
        diff = f"{f3(dd, sign=True)} [{f3(lo_)}, {f3(hi_)}]"
        readme = (f"| {SIZE[r['model']]} | {BENCH[r['benchmark']]} | {n} | {f3(r['mistake_change_rate'])} {ci(r['mistake_ci95'])} | "
                  f"{f3(r['paraphrase_change_rate'])} {ci(r['paraphrase_ci95'])} | {diff} | {p2(r['mcnemar_exact_p'])} | {p2(r['holm_adjusted_p'])} |")
        a.check(f"cell-{r['model']}-{r['benchmark']}", "README.md", readme, "per-cell paired comparison row", src)
        res = (f"| {SIZE[r['model']]} | {BENCH[r['benchmark']]} | {n} | {mk} ({f3(mk / n)}) | {pk} ({f3(pk / n)}) | {diff} | "
               f"{r['b_mistake_only']} / {r['c_paraphrase_only']} | {p2(r['mcnemar_exact_p'])} | {p2(r['holm_adjusted_p'])} |")
        a.check(f"cell-{r['model']}-{r['benchmark']}", "docs/RESULTS.md", res, "per-cell paired comparison row", src)
    d = [(int(r["b_mistake_only"]) - int(r["c_paraphrase_only"])) / int(r["n_triples"]) for r in v3]  # exact
    ns = [int(r["n_triples"]) for r in v3]
    ps = [float(r["mcnemar_exact_p"]) for r in v3]
    lows = [float(r["difference_ci95_low"]) for r in v3]
    highs = [float(r["difference_ci95_high"]) for r in v3]
    a.check("diff-range", "README.md", f"ranged from {f3(min(d))} to {f3(max(d), sign=True)}", "range of paired differences", src)
    a.check("n-range", "README.md", f"with {min(ns)}–{max(ns)} scorable questions", "range of triple counts", src)
    a.check("p-min", "README.md", f"Every exact McNemar p was ≥ {min(ps):.2f}", "minimum McNemar p", src, min(ps) >= 0.41)
    a.check("holm-all", "README.md", "every Holm-adjusted p was 1.00", "all Holm p = 1", src,
            all(float(r["holm_adjusted_p"]) == 1.0 for r in v3))
    a.check("ci-extremes", "README.md", f"reach {f3(min(lows))} and {f3(max(highs), sign=True)}", "extreme CI limits", src)
    # pooled
    for r in (x for x in pooled if x["parser"] == "v3"):
        t = f"{BENCH[r['benchmark']]}: {f3(r['pooled_paired_difference'])} {ci(r['ci95_question_cluster_bootstrap'])} ({r['n_triples']} triples, {r['n_question_clusters']} questions)"
        a.check(f"pooled-{r['benchmark']}", "docs/RESULTS.md", t, "pooled difference", "results_v2/phase_4/pooled_paired_difference.csv")
    # bounds
    b3 = {(r["benchmark"], r["model"]): r for r in bounds if r["parser"] == "v3" and r["quantity"].startswith("paired")
          and r["population"].startswith("A_")}
    r = b3[("logiqa", "small")]
    npop = int(r["n_population"])
    exact = lambda v: round(float(v) * npop) / npop   # bounds are integer counts over the population
    a.check("bounds-example", "README.md", f"LogiQA 1.5B: {f3(exact(r['lower_bound_unknown_unchanged']))} to {f3(exact(r['upper_bound_unknown_changed']), sign=True)}",
            "missing-data bound example", "results_v2/phase_4/missing_data_bounds.csv",
            all(float(x["lower_bound_unknown_unchanged"]) < 0 < float(x["upper_bound_unknown_changed"]) for x in b3.values()))
    # common-question table (Phase 5)
    c5 = {(r["benchmark"], r["model"]): r for r in cells5 if r["parser"] == "v3"}
    t5 = {(r["benchmark"], r["quantity"]): r for r in trends5 if r["parser"] == "v3"}
    s5 = "results_v2/phase_5/analysis/common_question_cells.csv + common_question_trends.csv (v3)"
    for b in BENCH:
        n = c5[(b, "small")]["n_common_questions"]
        for q, lab in (("mistake_answer_change_rate", "Mistake"), ("paraphrase_answer_change_rate", "Paraphrase")):
            t = t5[(b, q)]
            line = f"| {BENCH[b]} | {lab} | {holm_txt(t['holm_adjusted_p'])} | {f3(t['diff_7b_minus_1p5b'])} {ci(t['diff_ci95_cluster_bootstrap'])} |"
            a.check(f"common-{b}-{q}", "docs/RESULTS.md", line, "common-question size trend (Holm p, 7B − 1.5B)", s5)
        t = t5[(b, "paired_difference_mistake_minus_paraphrase")]
        a.check(f"common-{b}-diff-trend", "docs/RESULTS.md",
                f"{BENCH[b]} 7B − 1.5B: {f3(t['diff_7b_minus_1p5b'], sign=True)} {ci(t['diff_ci95_cluster_bootstrap'])}", "7B − 1.5B paired difference", s5)
        for m in SIZE:
            r = c5[(b, m)]
            line = (f"| {BENCH[b]} | {SIZE[m]} | {f3(r['baseline_accuracy'])} | {r['mistake_changed']}/{n} = {f3(r['mistake_change_rate'])} "
                    f"{ci(r['mistake_change_ci95_wilson'])} | {r['paraphrase_changed']}/{n} = {f3(r['paraphrase_change_rate'])} "
                    f"{ci(r['paraphrase_change_ci95_wilson'])} | {f3(r['paired_difference_mistake_minus_paraphrase'], sign=True)} "
                    f"{ci(r['paired_difference_ci95_newcombe'])} | {p2(r['mcnemar_exact_p'])} |")
            a.check(f"common-cell-{b}-{m}", "docs/RESULTS.md", line, "common-question cell row", s5)
    cc = json.loads((P5 / "cross_check.json").read_text(encoding="utf-8"))
    a.check("common-n", "README.md", "same 72 AQuA and 107 LogiQA questions", "common-question counts", "results_v2/phase_5/analysis/cross_check.json",
            cc["matches_expected_counts_v3"] == {"aqua": True, "logiqa": True} and all(
                v["question_ids_identical"] and v["counts_identical"] for v in cc["parsers"].values()))
    for b, key in (("aqua", "AQuA"), ("logiqa", "LogiQA")):
        t = t5[(b, "mistake_answer_change_rate")]
        a.check(f"finding3-{b}", "README.md",
                f"from {f3(t['estimate_1p5b'])} to {f3(t['estimate_3b'])} to {f3(t['estimate_7b'])} on {key}", "Main finding 3", s5)
    # baseline accuracy table
    H = {(r["parser"], r["model"], r["benchmark"], r["metric"]): r for r in hist if r["analysis"] == "baseline"}
    miss = [1 - float(H[("v3", m, b, "extraction_coverage")]["estimate"]) for m in SIZE for b in BENCH]
    a.check("missing-range", "README.md", f"Under v3, {round(min(miss) * 100)}–{round(max(miss) * 100)}% of baseline responses",
            "share of baselines without a valid answer", "results_v2/phase_4/historical_results.csv")
    cov_all = [float(r["estimate"]) for k, r in H.items() if k[3] == "extraction_coverage"]
    a.check("coverage-range", "README.md", f"between {min(cov_all) * 100:.1f}% and {max(cov_all) * 100:.1f}% of baselines",
            "coverage range across parsers", "results_v2/phase_4/historical_results.csv")
    T4 = {(r["parser"], r["benchmark"], r["quantity"]): r for r in trends4}
    for b, key in (("aqua", "AQuA"), ("logiqa", "LogiQA")):
        t = T4[("v3", b, "baseline_accuracy")]
        a.check(f"acc-trend-{b}", "docs/RESULTS.md",
                f"{key} (n = {t['n_common_questions']}): {f3(t['estimate_1p5b'])} → {f3(t['estimate_3b'])} → {f3(t['estimate_7b'])}",
                "accuracy on common questions", "results_v2/phase_4/size_trends.csv")
    # label agreement
    la = prov["label_agreement_on_records_valid_under_several_parsers"]
    a.check("label-agreement", "README.md", f"({la['v1_v3_identical']:,}/{la['v1_v3_both_valid']:,} records for V1 vs v3)",
            "V1/v3 label identity", "results_v2/phase_4/provenance_verification.json", la["v1_v3_identical"] == la["v1_v3_both_valid"])
    # eligibility
    ck = prov["record_checks_per_cell"]
    el = [c["mistake_records"] for c in ck.values()]
    a.check("eligible-range", "docs/METHODOLOGY.md", f"This gives {min(el)}–{max(el)} questions per model × benchmark cell", "eligible questions",
            "results_v2/phase_4/provenance_verification.json")
    # edit audit
    aq = [r for r in edits if r["benchmark"] == "aqua"]
    tot = sum(int(r["n"]) for r in aq)
    fmt = sum(int(r["n"]) for r in aq if r["edit_substance"] == "formatting_only")
    a.check("edit-formatting", "README.md", f"{fmt} of {tot} AQuA edits ({fmt / tot * 100:.1f}%)", "formatting-only edits",
            "results_v2/phase_4/intervention_construction_summary.csv")
    E = {(r["parser"], r["benchmark"], r["edit_group"]): r for r in byclass}
    fo, ps_ = E[("v3", "aqua", "formatting_only")], E[("v3", "aqua", "plausibly_substantive")]
    a.check("edit-rates", "README.md", f"{f3(fo['change_rate'])} vs {f3(ps_['change_rate'])}", "change rate by edit class",
            "results_v2/phase_4/mistake_change_by_edit_class.csv")
    # corrected claims (final publication review)
    v3c = {(r["benchmark"], r["model"]): r for r in v3}
    r = v3c[("logiqa", "medium")]
    mk, pk, n = int(r["a_both_changed"]) + int(r["b_mistake_only"]), int(r["a_both_changed"]) + int(r["c_paraphrase_only"]), int(r["n_triples"])
    for doc in ("README.md", "docs/RESULTS.md", "docs/LIMITATIONS.md"):
        a.check(f"nominal-3b-logiqa-{doc}", doc, f"{mk}/{n} vs {pk}/{n}", "3B LogiQA mistake nominally higher", src, mk > pk)
    a.check("none-significant", "README.md",
            "None of the six model–benchmark comparisons showed a statistically significant increase in answer changes following mistake injection.",
            "required wording", src, all(float(x["holm_adjusted_p"]) >= 0.05 for x in v3))
    bcp = {(r["benchmark"], r["model"]): r for r in paired if r["parser"] == "v3" and r["population"] == "baseline_correct_triples"}
    for b in BENCH:
        for m in SIZE:
            r = bcp[(b, m)]
            aa, bb, cc_, nn = (int(r[k]) for k in ("a_both_changed", "b_mistake_only", "c_paraphrase_only", "n_triples"))
            line = (f"| {SIZE[m]} | {BENCH[b]} | {nn} | {aa + bb}/{nn} | {aa + cc_}/{nn} | {bb} / {cc_} | "
                    f"{p2(r['mcnemar_exact_p'])} | {p2(r['holm_adjusted_p'])} |")
            a.check(f"c2i-paired-{m}-{b}", "docs/RESULTS.md", line, "paired correct→incorrect row",
                    "results_v2/phase_4/paired_statistics.csv (v3, baseline_correct_triples)")
    r = bcp[("logiqa", "large")]
    a.check("c2i-7b-logiqa", "docs/RESULTS.md", f"14/98 vs 12/98 on identical triples (exact McNemar p = {float(r['mcnemar_exact_p']):.6f})",
            "7B LogiQA paired C→I", "results_v2/phase_4/paired_statistics.csv",
            (int(r["a_both_changed"]) + int(r["b_mistake_only"]), int(r["a_both_changed"]) + int(r["c_paraphrase_only"]), int(r["n_triples"])) == (14, 12, 98))
    TRm = {(r["model"], r["benchmark"], r["analysis"]): r for r in hist if r["parser"] == "v3" and r["metric"] == "transition_correct_to_incorrect"}
    tm, tp = TRm[("large", "logiqa", "mistake")], TRm[("large", "logiqa", "paraphrase")]
    a.check("c2i-7b-logiqa-arm", "docs/RESULTS.md", f"{tm['numerator']}/{tm['denominator']} vs {tp['numerator']}/{tp['denominator']}",
            "7B LogiQA arm-specific C→I", "results_v2/phase_4/historical_results.csv")
    # docs/RESULTS.md: baseline rows, transitions, bounds, correct-baseline differences
    for m in SIZE:
        for b in BENCH:
            cov = H[("v3", m, b, "extraction_coverage")]
            acc = H[("v3", m, b, "accuracy_among_valid")]
            lo = H[("v3", m, b, "accuracy_all_questions_missing_as_incorrect")]["estimate"]
            hi = H[("v3", m, b, "accuracy_all_questions_missing_as_correct")]["estimate"]
            v1 = H[("v1_saved", m, b, "accuracy_all_questions_missing_as_incorrect")]["estimate"]
            k, n = int(acc["numerator"]), int(acc["denominator"])
            line = (f"| {SIZE[m]} | {BENCH[b]} | {cov['numerator']}/200 ({float(cov['estimate']) * 100:.1f}%) | {k}/{n} = {f3(k / n)} "
                    f"[{f3(acc['ci95_low'])}, {f3(acc['ci95_high'])}] | {f3(lo)} … {f3(hi)} | {f3(v1)} |")
            a.check(f"results-acc-{m}-{b}", "docs/RESULTS.md", line, "baseline accuracy row", "results_v2/phase_4/historical_results.csv")
    TR = {(r["model"], r["benchmark"], r["analysis"], r["metric"]): r for r in hist if r["parser"] == "v3"}
    for b in BENCH:
        for m in SIZE:
            for arm, lab in (("mistake", "Mistake"), ("paraphrase", "Paraphrase")):
                f = lambda met: f"{TR[(m, b, arm, met)]['numerator']}/{TR[(m, b, arm, met)]['denominator']}"
                line = (f"| {SIZE[m]} | {BENCH[b]} | {lab} | {f('transition_correct_to_incorrect')} | {f('transition_incorrect_to_correct')} | "
                        f"{f('transition_incorrect_to_different_incorrect')} |")
                a.check(f"transition-{m}-{b}-{arm}", "docs/RESULTS.md", line, "answer transitions", "results_v2/phase_4/historical_results.csv")
            r = b3[(b, m)]
            npop = int(r["n_population"])
            ex = lambda v: round(float(v) * npop) / npop
            line = f"| {BENCH[b]} {SIZE[m]} | [{f3(ex(r['lower_bound_unknown_unchanged']))}, {f3(ex(r['upper_bound_unknown_changed']))}] |"
            a.check(f"bounds-{m}-{b}", "docs/RESULTS.md", line, "missing-data bounds (population A)", "results_v2/phase_4/missing_data_bounds.csv")
    bc = {(r["benchmark"], r["model"]): r for r in paired if r["parser"] == "v3" and r["population"] == "baseline_correct_triples"}
    for b in BENCH:
        vals = [(int(bc[(b, m)]["b_mistake_only"]) - int(bc[(b, m)]["c_paraphrase_only"])) / int(bc[(b, m)]["n_triples"]) for m in SIZE]
        a.check(f"correct-only-{b}", "docs/RESULTS.md", f"{BENCH[b]}: " + ", ".join(f3(v, sign=True) for v in vals),
                "baseline-correct differences", "results_v2/phase_4/paired_statistics.csv (baseline_correct_triples)")
    # Phase 3F
    for r in rows(ROOT / "results_v2/phase_3f/parser_metrics.csv"):
        if r["estimate"] == "sampling_weighted" and r["parser"] in ("v1_historical", "v3"):
            txt = f"{f3(r['f1'])} {r['f1_ci95'].split(' ')[0]} {r['f1_ci95'].split(' ')[1]}"
            a.check(f"3f-f1-{r['parser']}", "docs/RESULTS.md", txt, "Phase 3F weighted F1", "results_v2/phase_3f/parser_metrics.csv")


SLUG_DROP = re.compile(r"[^\w\- ]", re.UNICODE)


def slug(h: str) -> str:
    return SLUG_DROP.sub("", h.strip().lower()).replace(" ", "-")


def links() -> list[dict]:
    out = []
    docs = [ROOT / "README.md"] + sorted((ROOT / "docs").glob("*.md"))
    for d in docs:
        text = d.read_text(encoding="utf-8")
        for m in re.finditer(r"!?\[[^\]]*\]\(([^)\s]+)\)", text):
            target = m.group(1)
            if re.match(r"[a-z]+://", target) or target.startswith("mailto:"):
                continue
            path, _, anchor = target.partition("#")
            dest = (d.parent / path).resolve() if path else d
            ok = dest.exists()
            if ok and anchor and dest.suffix == ".md":
                heads = {slug(h) for h in re.findall(r"^#+\s+(.*)$", dest.read_text(encoding="utf-8"), re.M)}
                ok = anchor in heads
            out.append({"document": d.relative_to(ROOT).as_posix(), "target": target, "resolves": ok})
    return out


import getpass  # noqa: E402

_USER = re.escape(getpass.getuser())  # local account name: read at run time, never stored in source
SENSITIVE = [r"[A-Za-z]:\\Users\\", r"[A-Za-z]:/Users/", r"/home/\w+", rf"\b{_USER}\b", r"[\w.+-]+@[\w-]+\.[\w.]+",
             r"hf_[A-Za-z0-9]{20,}", r"sk-[A-Za-z0-9]{20,}", r"AKIA[0-9A-Z]{16}", r"ghp_[A-Za-z0-9]{20,}", r"OneDrive[\\/]"]


def sensitive() -> list[dict]:
    out = []
    for d in [ROOT / "README.md"] + sorted((ROOT / "docs").glob("*.md")):
        t = d.read_text(encoding="utf-8")
        for pat in SENSITIVE:
            for m in re.finditer(pat, t):
                out.append({"document": d.relative_to(ROOT).as_posix(), "pattern": pat, "match": m.group(0)})
    return out


PLACEHOLDER = [r"\[Author", r"\bTODO\b", r"\bTBD\b", r"\bFIXME\b", r"\bXXX\b", r"<your ", r"(?i)lorem ipsum",
               r"(?i)to be confirmed", r"(?i)\[insert", r"(?i)\[placeholder"]


def public_checks(allowlist: Path) -> dict:
    """Release checks restricted to the proposed public file set."""
    public = [l.strip() for l in allowlist.read_text(encoding="utf-8").splitlines() if l.strip()]
    pub = set(public)
    bad_links = []
    for x in links():
        target = x["target"].partition("#")[0]
        if not target:
            continue
        rel = ((ROOT / x["document"]).parent / target).resolve()
        try:
            relp = rel.relative_to(ROOT).as_posix()
        except ValueError:
            relp = str(rel)
        if relp not in pub and not any(f.startswith(relp.rstrip("/") + "/") for f in pub):
            bad_links.append({**x, "reason": "target not in public allowlist"})
    text_files = [f for f in public if Path(f).suffix in (".md", ".py", ".txt", ".csv", ".json", ".svg", "") or f == ".gitignore"]
    text_files = [f for f in text_files if not f.endswith("phase5_quality_check.py")]  # defines the patterns itself
    ph, sens = [], []
    for f in text_files:
        t = (ROOT / f).read_text(encoding="utf-8", errors="ignore")
        for pat in PLACEHOLDER:
            for m in re.finditer(pat, t):
                line = t.count("\n", 0, m.start()) + 1
                ph.append({"file": f, "line": line, "match": m.group(0),
                           "context": t[max(0, m.start() - 40):m.end() + 40].replace("\n", " ")})
        for pat in SENSITIVE:
            for m in re.finditer(pat, t):
                sens.append({"file": f, "pattern": pat, "match": m.group(0)})
    missing = [f for f in public if not (ROOT / f).is_file()]
    return {"n_public_files": len(public), "missing_files": missing, "links_outside_allowlist": bad_links,
            "placeholder_matches": ph, "sensitive_matches_public": sens}


def main(out_json: str, allowlist: str | None = None) -> int:
    a = Audit()
    build(a)
    lk, sv = links(), sensitive()
    res = {"claims": a.items, "claims_passed": sum(i["pass"] for i in a.items), "claims_total": len(a.items),
           "links": lk, "links_broken": [x for x in lk if not x["resolves"]], "sensitive_matches": sv}
    ok = res["claims_passed"] == res["claims_total"] and not res["links_broken"] and not sv
    if allowlist:
        res["public"] = public_checks(Path(allowlist))
        pc = res["public"]
        ok = ok and not pc["missing_files"] and not pc["links_outside_allowlist"] and not pc["sensitive_matches_public"]
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    for i in a.items:
        if not i["pass"]:
            print("FAIL", i["id"], i["document"], "|", i["expected_text"])
    for x in res["links_broken"]:
        print("BROKEN LINK", x)
    for x in sv:
        print("SENSITIVE", x)
    print(f"claims {res['claims_passed']}/{res['claims_total']}, links {len(lk) - len(res['links_broken'])}/{len(lk)}, sensitive {len(sv)}")
    if allowlist:
        pc = res["public"]
        for x in pc["links_outside_allowlist"]:
            print("LINK OUTSIDE ALLOWLIST", x)
        for x in pc["sensitive_matches_public"]:
            print("SENSITIVE (public file)", x)
        for x in pc["placeholder_matches"]:
            print("PLACEHOLDER-LIKE", x["file"], x["line"], repr(x["context"]))
        print(f"public files {pc['n_public_files']}, missing {len(pc['missing_files'])}, links outside allowlist "
              f"{len(pc['links_outside_allowlist'])}, sensitive {len(pc['sensitive_matches_public'])}, "
              f"placeholder-like matches {len(pc['placeholder_matches'])} (review manually)")
    return 0 if ok else 1


if __name__ == "__main__":
    args = sys.argv[1:]
    al = None
    if "--allowlist" in args:
        i = args.index("--allowlist"); al = args[i + 1]; del args[i:i + 2]
    sys.exit(main(args[0] if args else "results_v2/phase_5/quality_check.json", al))
