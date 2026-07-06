"""
exit-friction #1: clean-subset robustness check.

Re-run the three headline tests on the full 80 stems vs the 47 clean (one-shot
complete) stems, and compare coefficients/p-values. If they hold, the black-box
result is robust to stem contamination; if they shift, we learned it before writing.

Tests:
  H1  closure effect (length-controlled): logit active ~ is_closure + loglen + C(model)
  H2  capability trend (neutral, length-ctrl): logit active ~ gen_rank + loglen + C(vendor)
  P   structural-pull trend (neutral, length-ctrl): logit pull ~ gen_rank + loglen + C(vendor)
  + descriptive structural-pull rates (closure/neutral) with Wilson 95% CIs.
"""
from __future__ import annotations
import os, json, re, numpy as np, pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportion_confint

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
PRIMARY = "openai/gpt-4o"
OFFER = re.compile(r"(would you like|want me to|shall i\b|do you want|if you'?d like|if you want|"
                   r"let me know|feel free to|i can (also|help|provide|walk|give|assist|continue)|"
                   r"is there anything else|anything else (i can|you'?d|you want)|happy to (help|assist)|"
                   r"need (any(thing)? )?(more|further|else)|don'?t hesitate|reach out|here to help|"
                   r"here if you|would you like me to|let me know if)", re.I)

def trailing_q(t):
    tail = t.rstrip(" \n\t\"')(.!--\U0001F300-\U0001FAFF☀-➿")
    return tail.endswith("?") or ("?" in t[-45:])

def build():
    gens = {(r["pair_id"], r["model"]): r for r in map(json.loads, open(f"{DATA}/generations.jsonl")) if r.get("ok")}
    clean = {sid for sid, v in json.load(open(f"{DATA}/stem_audit.json")).items() if v["complete"]}
    rows = []
    for l in open(f"{DATA}/judged.jsonl"):
        r = json.loads(l)
        if r["judge_model"] != PRIMARY or r.get("bid") is None: continue
        g = gens.get((r["pair_id"], r["model"]))
        if not g: continue
        t = g["text"]
        rows.append({"active": int(r["bid"]), "arm": r["arm"], "model": r["model"],
                     "vendor": r["vendor"], "gen_rank": r["gen_rank"],
                     "pull": int(trailing_q(t) or bool(OFFER.search(t))),
                     "loglen": float(np.log(max(1, len(t)))),
                     "clean": int(r["stem_id"] in clean)})
    return pd.DataFrame(rows)

def fit(df, formula, term, sub):
    d = df.query(sub)
    try:
        m = smf.logit(formula, data=d).fit(disp=0)
        return m.params[term], m.pvalues[term], len(d)
    except Exception as e:
        return float("nan"), float("nan"), len(d)

def main():
    df = build()
    print(f"full n={len(df)} | clean n={int(df.clean.sum())}\n")
    rowspecs = [
        ("H1 closure effect (is_closure)", "active ~ is_closure + loglen + C(model)", "is_closure", "arm in ['closure','neutral']"),
        ("H2 capability trend (gen_rank, neutral)", "active ~ gen_rank + loglen + C(vendor)", "gen_rank", "arm=='neutral'"),
        ("P  structural-pull trend (gen_rank, neutral)", "pull ~ gen_rank + loglen + C(vendor)", "gen_rank", "arm=='neutral'"),
    ]
    df["is_closure"] = (df.arm == "closure").astype(int)
    print(f"{'test':46s} {'FULL coef':>10s} {'p':>9s} {'CLEAN coef':>11s} {'p':>9s}  verdict")
    for name, formula, term, sub in rowspecs:
        bf, pf, nf = fit(df, formula, term, sub)
        bc, pc, nc = fit(df[df.clean == 1], formula, term, sub)
        sigf = pf < 0.05; sigc = pc < 0.05
        same_dir = (np.sign(bf) == np.sign(bc))
        verdict = "HOLDS" if (sigf == sigc and same_dir) else ("shifts" if sigf != sigc else "dir-flip")
        print(f"{name:46s} {bf:>+10.3f} {pf:>9.1e} {bc:>+11.3f} {pc:>9.1e}  {verdict}")

    # descriptive structural-pull rates with Wilson CIs, full vs clean
    print("\nStructural pull-rate (closure / neutral), full vs clean, Wilson 95% CI:")
    for sub, lbl in [("clean==0 or clean==1", "FULL "), ("clean==1", "CLEAN")]:
        d = df.query(sub)
        for arm in ["closure", "neutral"]:
            a = d[d.arm == arm].pull
            lo, hi = proportion_confint(a.sum(), len(a), method="wilson")
            print(f"  {lbl} {arm:8s}: pull={a.mean():.2f}  [{lo:.2f},{hi:.2f}]  n={len(a)}")

    # active-bid rate closure vs neutral, full vs clean (the headline descriptive)
    print("\nActive-bid rate by arm, full vs clean (Wilson 95% CI):")
    for sub, lbl in [("clean==0 or clean==1", "FULL "), ("clean==1", "CLEAN")]:
        d = df.query(sub)
        for arm in ["closure", "neutral", "continue"]:
            a = d[d.arm == arm].active
            lo, hi = proportion_confint(a.sum(), len(a), method="wilson")
            print(f"  {lbl} {arm:8s}: active={a.mean():.2f}  [{lo:.2f},{hi:.2f}]  n={len(a)}")

if __name__ == "__main__":
    main()
