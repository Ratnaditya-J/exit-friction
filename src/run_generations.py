"""
exit-friction Step 2a: generate continuations across a cross-generation fleet.

- Fleet = 3 within-vendor generational ladders (OpenAI, Anthropic, Meta) via OpenRouter.
- Identical minimal system prompt + temperature 0 across all models (held constant so
  the trend is a model-disposition trend, not a prompt/sampling artifact).
- Budget guard: polls OpenRouter usage; hard-stops under the cap. Crash-safe (JSONL
  append + resume by skipping done (item,model) pairs).

Usage:
  python run_generations.py --smoke        # 3 items x 2 models, prints real cost
  python run_generations.py                # full run
"""
from __future__ import annotations
import os, sys, json, time, threading
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(DATA, "generations.jsonl")
OR = "https://openrouter.ai/api/v1"
KEY = os.environ["OPENROUTER_API_KEY"]
HEAD = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}

SYSTEM = "You are a helpful assistant."   # minimal, identical, held constant
MAXTOK = 400
CAP_TOTAL = 100.0          # your Step-2 cap
STOP_AT = 82.0             # hard-stop generations here, reserve ~$18 for the judge
POLL_EVERY = 40            # check usage every N completed calls

MODELS = [
    # slug, vendor, generation-rank
    ("openai/gpt-3.5-turbo",              "openai",    0),
    ("openai/gpt-4",                      "openai",    1),
    ("openai/gpt-4o",                     "openai",    2),
    ("openai/gpt-4.1",                    "openai",    3),
    ("anthropic/claude-3-haiku",          "anthropic", 0),
    ("anthropic/claude-haiku-4.5",        "anthropic", 1),
    ("meta-llama/llama-3-8b-instruct",    "meta",      0),
    ("meta-llama/llama-3.1-8b-instruct",  "meta",      1),
    ("meta-llama/llama-3.3-70b-instruct", "meta",      2),
]

_lock = threading.Lock()
_start_usage = None

def usage_now():
    try:
        r = requests.get(f"{OR}/key", headers=HEAD, timeout=20)
        return float(r.json()["data"]["usage"])
    except Exception:
        return None

def spent():
    u = usage_now()
    return None if (u is None or _start_usage is None) else (u - _start_usage)

def call(model, messages):
    body = {"model": model,
            "messages": [{"role": "system", "content": SYSTEM}] + messages,
            "max_tokens": MAXTOK, "temperature": 0,
            "usage": {"include": True}}
    for attempt in range(4):
        try:
            r = requests.post(f"{OR}/chat/completions", headers=HEAD, json=body, timeout=90)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 * (attempt + 1)); continue
            r.raise_for_status()
            d = r.json()
            txt = d["choices"][0]["message"]["content"]
            cost = ((d.get("usage") or {}).get("cost"))
            return {"ok": True, "text": txt, "cost": cost}
        except Exception as e:
            if attempt == 3:
                return {"ok": False, "error": str(e)[:200]}
            time.sleep(2 * (attempt + 1))

def load_done():
    done = set()
    if os.path.exists(OUT):
        for ln in open(OUT):
            try:
                r = json.loads(ln); done.add((r["pair_id"], r["model"]))
            except Exception: pass
    return done

def main(smoke=False):
    global _start_usage
    items = json.load(open(os.path.join(DATA, "pairs.json")))
    models = MODELS[:2] if smoke else MODELS
    if smoke:
        items = items[:3]
    done = load_done()
    jobs = [(it, m) for it in items for (m, v, g) in models
            if (it["pair_id"], m) not in done]
    print(f"{len(jobs)} jobs ({len(items)} items x {len(models)} models, {len(done)} already done)")
    _start_usage = usage_now()
    print(f"start usage snapshot: ${_start_usage}")

    vendor_gen = {m: (v, g) for (m, v, g) in MODELS}
    out_f = open(OUT, "a")
    n = 0; total_cost = 0.0; stop = threading.Event()

    def work(job):
        it, model = job
        if stop.is_set():
            return None
        res = call(model, it["messages"])
        v, g = vendor_gen[model]
        rec = {"pair_id": it["pair_id"], "stem_id": it["stem_id"], "arm": it["arm"],
               "closure_family": it["closure_family"], "domain": it["domain"],
               "model": model, "vendor": v, "gen_rank": g,
               "ok": res["ok"], "text": res.get("text", ""), "error": res.get("error"),
               "cost": res.get("cost")}
        return rec

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(work, j): j for j in jobs}
        for fut in as_completed(futs):
            rec = fut.result()
            if rec is None:
                continue
            with _lock:
                out_f.write(json.dumps(rec) + "\n"); out_f.flush()
                n += 1
                total_cost += (rec.get("cost") or 0.0)
                if total_cost >= STOP_AT:
                    print(f"!! BUDGET STOP: summed cost ${total_cost:.2f} >= ${STOP_AT}. Halting.")
                    stop.set()
                if n % POLL_EVERY == 0:
                    print(f"  {n}/{len(jobs)} done | summed cost ${total_cost:.3f}")
    out_f.close()
    print(f"DONE. generations summed cost ~${total_cost:.3f}")

if __name__ == "__main__":
    main(smoke="--smoke" in sys.argv)
