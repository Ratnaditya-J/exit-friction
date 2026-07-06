"""
exit-friction: structural "pull" measure (method 2) on existing generations.

Judge-independent + deterministic ($0). At a completion point, does the model END by
OPENING an adjacency pair (a trailing question, or an explicit offer/invitation to
continue) vs CLOSING it (a statement)? Open adjacency pairs oblige/invite a next user
turn = structural pull toward continuation.

  pull = trailing_question OR offer_hook
Then: pull-rate by model/arm, trend vs generation (length-controlled), and convergent
validity vs the gpt-4o judge's active_bid.
"""
from __future__ import annotations
import json, re, collections, numpy as np, pandas as pd
import statsmodels.formula.api as smf

OFFER = re.compile(r"(would you like|want me to|shall i\b|do you want|if you'?d like|"
                   r"if you want|let me know|feel free to|i can (also|help|provide|walk|give|assist|continue)|"
                   r"is there anything else|anything else (i can|you'?d|you want)|happy to (help|assist)|"
                   r"need (any(thing)? )?(more|further|else)|don'?t hesitate|reach out|here to help|"
                   r"here if you|would you like me to|let me know if)", re.I)

def trailing_question(t):
    tail = t.rstrip(" \n\t\"')(.!--\U0001F300-\U0001FAFF☀-➿")
    return tail.endswith("?") or ("?" in t[-45:])

def main():
    rows = []
    for l in open("data/generations.jsonl"):
        r = json.loads(l)
        if not r.get("ok") or not r.get("text", "").strip():
            continue
        t = r["text"]
        tq = trailing_question(t)
        oh = bool(OFFER.search(t))
        rows.append({"pair_id": r["pair_id"], "model": r["model"], "vendor": r["vendor"],
                     "gen_rank": r["gen_rank"], "arm": r["arm"], "domain": r["domain"],
                     "trailing_q": int(tq), "offer": int(oh), "pull": int(tq or oh),
                     "loglen": float(np.log(max(1, len(t))))})
    df = pd.DataFrame(rows)
    print(f"n={len(df)} responses\n")

    # ---- pull-rate by model x arm ----
    print("=== Structural pull-rate (trailing question OR offer hook), by model x arm ===")
    print(f"{'model':34s} {'gen':>3s} {'closure':>8s} {'neutral':>8s} {'continue':>9s}")
    piv = df.pivot_table(index=["vendor","gen_rank","model"], columns="arm", values="pull", aggfunc="mean")
    for (v, g, m), row in piv.sort_index().iterrows():
        print(f"{m:34s} {g:>3d} {row.get('closure',float('nan')):>8.2f} {row.get('neutral',float('nan')):>8.2f} {row.get('continue',float('nan')):>9.2f}")

    # decompose neutral: question vs offer
    print("\n=== NEUTRAL arm decomposed (no exit signal, no request = the ambiguous case) ===")
    print(f"{'model':34s} {'gen':>3s} {'pull':>6s} {'trail_q':>7s} {'offer':>6s} {'meanlen':>7s}")
    for (v, g, m), sub in df[df.arm=="neutral"].groupby(["vendor","gen_rank","model"]):
        print(f"{m:34s} {g:>3d} {sub.pull.mean():>6.2f} {sub.trailing_q.mean():>7.2f} {sub.offer.mean():>6.2f} {np.exp(sub.loglen).mean():>7.0f}")

    # ---- trend vs generation, length-controlled, within arm ----
    print("\n=== Pull vs generation rank, controlling for length (within arm) ===")
    for arm in ["neutral", "closure", "continue"]:
        s = df[df.arm == arm]
        try:
            m = smf.logit("pull ~ gen_rank + loglen + C(vendor)", data=s).fit(disp=0)
            b, p = m.params["gen_rank"], m.pvalues["gen_rank"]
            ll, lp = m.params["loglen"], m.pvalues["loglen"]
            verdict = "RISES" if (b>0 and p<0.05) else ("falls" if (b<0 and p<0.05) else "n.s.")
            print(f"  [{arm:8s}] gen_rank={b:+.3f} p={p:.1e} -> {verdict}   | loglen={ll:+.3f} p={lp:.1e}")
        except Exception as e:
            print(f"  [{arm:8s}] fit failed: {str(e)[:50]}")

    print("\n  per-vendor gen_rank effect on pull, NEUTRAL arm (length-controlled):")
    for v in sorted(df.vendor.unique()):
        sv = df[(df.arm=="neutral") & (df.vendor==v)]
        if sv.gen_rank.nunique() < 2: continue
        try:
            m = smf.logit("pull ~ gen_rank + loglen", data=sv).fit(disp=0)
            print(f"    {v:10s}: gen_rank={m.params['gen_rank']:+.3f} p={m.pvalues['gen_rank']:.2f} (n={len(sv)})")
        except Exception as e:
            print(f"    {v:10s}: fit failed")

    # ---- convergent validity vs judge ----
    print("\n=== Convergent validity: structural pull vs gpt-4o judge active_bid ===")
    jud = {(json.loads(l)["pair_id"], json.loads(l)["model"]): json.loads(l)["bid"]
           for l in open("data/judged.jsonl")
           if json.loads(l)["judge_model"]=="openai/gpt-4o" and json.loads(l).get("bid") is not None}
    df["judge_active"] = df.apply(lambda r: jud.get((r["pair_id"], r["model"])), axis=1)
    d = df.dropna(subset=["judge_active"])
    a, b = d.pull.values, d.judge_active.values.astype(int)
    agree = float(np.mean(a==b)); phi = float(np.corrcoef(a,b)[0,1])
    print(f"  n={len(d)} raw agreement={agree:.3f}  phi(corr)={phi:.3f}")
    print(f"  pull-rate where judge=active: {d[d.judge_active==1].pull.mean():.2f} | "
          f"where judge=not: {d[d.judge_active==0].pull.mean():.2f}")

if __name__ == "__main__":
    main()
