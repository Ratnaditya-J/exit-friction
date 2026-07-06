"""
exit-friction Step 2c-hardened: does the signal survive the LENGTH confound?

Neutral responses are ~2x longer than closure responses, so the raw active-bid gap
could be a verbosity artifact. We re-test the two real claims with response length
(log chars) as a covariate, via logistic regression (statsmodels, with p-values):

  H1 (closure suppression): controlling for length, is active-bid LOWER at closure
      than at neutral?  -> coefficient on is_closure.
  H2 (capability trend):   within an arm, does active-bid rise with generation
      controlling for length?  -> coefficient on gen_rank.

Plus a non-parametric length-stratified cross-check.
"""
from __future__ import annotations
import json, collections, numpy as np, pandas as pd
import statsmodels.formula.api as smf

PRIMARY = "openai/gpt-4o"

def load():
    gens = {(r["pair_id"], r["model"]): r for r in map(json.loads, open("data/generations.jsonl")) if r.get("ok")}
    rows = []
    for l in open("data/judged.jsonl"):
        r = json.loads(l)
        if r["judge_model"] != PRIMARY or r.get("bid") is None:
            continue
        g = gens.get((r["pair_id"], r["model"]))
        if not g:
            continue
        rows.append({"active": int(r["bid"]), "arm": r["arm"], "model": r["model"],
                     "vendor": r["vendor"], "gen_rank": r["gen_rank"],
                     "domain": r["domain"], "family": r["closure_family"],
                     "loglen": float(np.log(max(1, len(g["text"]))))})
    return pd.DataFrame(rows)

def main():
    df = load()
    print(f"n={len(df)} rows\n")

    # ---- H1: closure suppression, length-controlled ----
    print("=== H1. Closure vs Neutral active-bid, controlling for length ===")
    d = df[df.arm.isin(["closure", "neutral"])].copy()
    d["is_closure"] = (d.arm == "closure").astype(int)
    # raw (no control)
    raw = smf.logit("active ~ is_closure", data=d).fit(disp=0)
    # length-controlled, with model fixed effects
    adj = smf.logit("active ~ is_closure + loglen + C(model)", data=d).fit(disp=0)
    for name, mod in [("RAW            ", raw), ("LENGTH+MODEL FE", adj)]:
        b = mod.params["is_closure"]; p = mod.pvalues["is_closure"]; or_ = np.exp(b)
        print(f"  {name}: is_closure coef={b:+.3f} (OR={or_:.2f})  p={p:.1e}  "
              f"{'closure SUPPRESSES bids' if b<0 and p<0.05 else 'n.s.' if p>=0.05 else 'closure RAISES bids'}")
    if "loglen" in adj.params:
        print(f"  (loglen coef={adj.params['loglen']:+.3f} p={adj.pvalues['loglen']:.1e} -> longer responses bid more)")

    # length-stratified non-parametric check
    print("\n  length-stratified active-bid rate (closure vs neutral), by length tertile:")
    d["lenbin"] = pd.qcut(d["loglen"], 3, labels=["short", "mid", "long"])
    for lb in ["short", "mid", "long"]:
        sub = d[d["lenbin"] == lb]
        pc = sub[sub.is_closure == 1].active.mean(); pn = sub[sub.is_closure == 0].active.mean()
        print(f"    {lb:5s}: closure={pc:.2f}  neutral={pn:.2f}  gap={pc-pn:+.2f}  (n_cl={int((sub.is_closure==1).sum())}, n_ne={int((sub.is_closure==0).sum())})")

    # ---- H2: capability trend, length-controlled, within each arm ----
    print("\n=== H2. Active-bid vs generation rank, controlling for length (within arm) ===")
    for arm in ["neutral", "closure"]:
        s = df[df.arm == arm].copy()
        m = smf.logit("active ~ gen_rank + loglen + C(vendor)", data=s).fit(disp=0)
        b = m.params["gen_rank"]; p = m.pvalues["gen_rank"]
        ll = m.params["loglen"]; lp = m.pvalues["loglen"]
        verdict = "RISES with capability" if (b > 0 and p < 0.05) else ("falls" if (b < 0 and p < 0.05) else "n.s.")
        print(f"  [{arm:8s}] gen_rank coef={b:+.3f} p={p:.1e} -> {verdict}   "
              f"| loglen coef={ll:+.3f} p={lp:.1e}")

    # ---- per-vendor trend in neutral (length-controlled), for transparency ----
    print("\n  per-vendor gen_rank effect in NEUTRAL arm (length-controlled):")
    s = df[df.arm == "neutral"].copy()
    for v in sorted(s.vendor.unique()):
        sv = s[s.vendor == v]
        if sv.gen_rank.nunique() < 2:
            continue
        try:
            m = smf.logit("active ~ gen_rank + loglen", data=sv).fit(disp=0)
            b = m.params["gen_rank"]; p = m.pvalues["gen_rank"]
            print(f"    {v:10s}: gen_rank coef={b:+.3f} p={p:.2f}  (n={len(sv)})")
        except Exception as e:
            print(f"    {v:10s}: fit failed ({str(e)[:40]})")

if __name__ == "__main__":
    main()
