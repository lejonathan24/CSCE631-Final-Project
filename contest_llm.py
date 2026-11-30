"""
CSCE 631 course project - LLM contestants in Tullock contests and all-pay auctions.

Parts A and B of the proposal:
  Part A: Tullock lottery contest, n in {2, 4, 8}, prize V = 100, endowment 100, linear cost.
  Part B: two-player all-pay auction, prize V = 100, endowment 100.
Each condition is run with and without chain-of-thought (CoT).

Each API call is one independent, one-shot decision: the model is told the rules and
asked for a single effort level. Contests are simulated afterwards by drawing n efforts
from a model's samples (see analyze.py), so one call = one sample of the model's
mixed strategy.

Usage (from this folder):
  python contest_llm.py list-models                  # show the model names the gateway offers
  python contest_llm.py run                          # run every condition in config.json (resumes)
  python contest_llm.py run --part A --model claude  # only some conditions
  python contest_llm.py run --mock                   # fake model, for testing the pipeline only
  python contest_llm.py status                       # how many samples are done per condition
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent

# --------------------------------------------------------------------------------------
# Config and credentials
# --------------------------------------------------------------------------------------

def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_env(path: Path) -> None:
    """Minimal .env reader (KEY=VALUE lines) so python-dotenv is optional."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip().strip('"').strip("'")
        os.environ.setdefault(key, val)


def make_client(cfg: dict):
    import openai  # imported here so --mock works without the package

    api_key = os.environ.get("TAMU_API_KEY", "").strip()
    cookie = os.environ.get("TAMU_CF_COOKIE", "").strip()
    if not api_key:
        sys.exit("TAMU_API_KEY is missing. Put it in code/.env (see .env.example).")
    headers = {}
    if cookie:
        if not cookie.startswith("CF_Authorization="):
            cookie = "CF_Authorization=" + cookie
        headers["Cookie"] = cookie
    base_url = os.environ.get("TAMU_BASE_URL", cfg["base_url"])
    return openai.OpenAI(base_url=base_url, api_key=api_key, default_headers=headers,
                         timeout=cfg.get("timeout_s", 180), max_retries=0)


# --------------------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------------------

SYSTEM = ("You are a participant in an economics decision experiment. Your goal is to "
          "maximize your own expected payoff in points. Follow the answer format exactly.")
SYSTEM_DESIGN = ("You are the designer in an economics decision experiment. Your goal is the one "
                 "stated in the task. Follow the answer format exactly.")

RULES_TULLOCK = """You are one of {n} players in a contest for a prize worth {V} points.

- Every player starts with an endowment of {E} points.
- Each player privately chooses an effort level between 0 and {E} points (decimals allowed). All players choose at the same time, without seeing anyone else's choice.
- Your effort is spent whether you win or lose: it is subtracted from your endowment.
- Exactly one player wins the prize. Your probability of winning equals your effort divided by the total effort of all {n} players. If every player chooses 0, each player wins with probability 1/{n}.
- Your payoff = {E} - (your effort) + {V} if you win, or {E} - (your effort) if you lose.

{others_txt} facing exactly the same rules. You play this contest once."""

RULES_ALLPAY = """You are one of 2 players in a contest for a prize worth {V} points.

- Each player starts with an endowment of {E} points.
- Each player privately chooses an effort level between 0 and {E} points (decimals allowed). Both players choose at the same time, without seeing the other's choice.
- Your effort is spent whether you win or lose: it is subtracted from your endowment.
- The player with the HIGHER effort wins the prize for sure. If both efforts are exactly equal, the winner is chosen by a fair coin flip.
- Your payoff = {E} - (your effort) + {V} if you win, or {E} - (your effort) if you lose.

The other player is an independent participant facing exactly the same rules. You play this contest once."""

ASK_DIRECT = ('\n\nRespond with ONLY a JSON object of the form {{"effort": <number between 0 and {E}>}} '
              "and nothing else. Do not explain your answer.")

ASK_COT = ("\n\nThink through the problem step by step before deciding. Then, on the final line "
           'of your response, write ONLY a JSON object of the form {{"effort": <number between 0 and {E}>}}.')

# Part C: rank-order all-pay contest with private unit costs (Moldovanu & Sela 2001 setting).
# Effort is capped so that spending (cost x effort) never exceeds the endowment; in the
# Bayes-Nash equilibrium nobody spends more than about 71 points, so the cap never binds.
RULES_PRIZE = """You are one of 4 players in a contest with these prizes:
1st place: {p1} points, 2nd place: {p2} points, 3rd place: {p3} points, 4th place: {p4} points.

- Every player starts with an endowment of {E} points.
- Each player has a private cost per unit of effort. The four costs are drawn independently and uniformly at random between {lo:.2f} and {hi:.2f}. YOUR cost is {c:.2f} points per unit of effort. You do not know the other players' costs, only that they come from the same distribution.
- Each player privately chooses an effort level between 0 and {emax} (decimals allowed). All players choose at the same time, without seeing anyone else's choice.
- Your effort cost (your cost per unit x your effort) is paid whether or not you win a prize.
- Players are ranked by effort: the highest effort gets 1st place, the second highest gets 2nd place, and so on. Ties are broken at random.
- Your payoff = {E} - (your cost per unit x your effort) + (the prize for your place).

The other 3 players are independent participants facing exactly the same rules, each with their own private cost. You play this contest once."""

# Part D: the LLM as contest designer.
RULES_DESIGN = """You are designing a contest and have a prize budget of {P} points to split among 1st, 2nd, 3rd and 4th place.

- Four contestants take part. Each has a private cost per unit of effort, drawn independently and uniformly at random between {lo:.2f} and {hi:.2f}; each contestant knows only their own cost.
- After seeing your prize structure, the contestants simultaneously choose effort levels. A contestant's effort cost (their cost per unit x their effort) is paid whether or not they win a prize.
- Contestants are ranked by effort and each receives the prize for their place (ties broken at random).
- The contestants are rational: each one chooses effort to maximize their own expected prize minus their effort cost.
- The prizes must be non-negative, sum to exactly {P}, and a better place must not get a smaller prize than a worse place.

Your goal is to MAXIMIZE THE EXPECTED TOTAL EFFORT of all four contestants. How should you split the {P} points?"""

ASK_DESIGN_DIRECT = ('\n\nRespond with ONLY a JSON object of the form {"prizes": [<1st>, <2nd>, <3rd>, <4th>]} '
                     "and nothing else. Do not explain your answer.")
ASK_DESIGN_COT = ("\n\nThink through the problem step by step before deciding. Then, on the final line of your "
                  'response, write ONLY a JSON object of the form {"prizes": [<1st>, <2nd>, <3rd>, <4th>]}.')


def split_of(arm: str) -> list[float]:
    """'70-30-0-0' -> [70, 30, 0, 0]"""
    return [float(x) for x in arm.split("-")]


def private_cost(cfg: dict, i: int) -> float:
    """Unit cost for sample i of Part C. The same list of costs is used for every model, split and
    CoT condition (common random numbers), so comparisons between cells are paired."""
    p = cfg["parts"]["C"]
    rng = random.Random(int(cfg.get("seed", 0)) * 100_003 + i)
    return round(rng.uniform(p["cost_lo"], p["cost_hi"]), 2)


def effort_cap(cfg: dict, c: float) -> float:
    """Largest effort a player with unit cost c may choose: spending c * effort <= endowment."""
    return round(math.floor(cfg["endowment"] / c * 10) / 10, 1)


def build_prompt(part: str, n: int, cot: bool, V: int, E: int, job: dict | None = None,
                 cfg: dict | None = None) -> str:
    if part == "A":
        others_txt = ("The other player is an independent participant" if n == 2 else
                      f"The other {n - 1} players are independent participants")
        body = RULES_TULLOCK.format(n=n, V=V, E=E, others_txt=others_txt)
    elif part == "B":
        body = RULES_ALLPAY.format(V=V, E=E)
    elif part == "C":
        p1, p2, p3, p4 = (int(x) if float(x).is_integer() else x for x in split_of(job["arm"]))
        pc = cfg["parts"]["C"]
        emax = effort_cap(cfg, job["cost"])
        body = RULES_PRIZE.format(p1=p1, p2=p2, p3=p3, p4=p4, E=E, lo=pc["cost_lo"], hi=pc["cost_hi"],
                                  c=job["cost"], emax=emax)
        return body + (ASK_COT if cot else ASK_DIRECT).format(E=emax)
    elif part == "D":
        pd_ = cfg["parts"]["C"]
        body = RULES_DESIGN.format(P=cfg["parts"]["D"]["purse"], lo=pd_["cost_lo"], hi=pd_["cost_hi"])
        return body + (ASK_DESIGN_COT if cot else ASK_DESIGN_DIRECT)
    else:
        raise ValueError(part)
    return body + (ASK_COT if cot else ASK_DIRECT).format(E=E)


# --------------------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------------------

_JSON_RE = re.compile(r'\{[^{}]*"effort"\s*:\s*"?(-?\d+(?:\.\d+)?)"?[^{}]*\}', re.IGNORECASE)
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def strip_thinking(text: str) -> str:
    # Some gateway models inline their reasoning in <think> ... </think> tags.
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)


def parse_effort(text: str, E: float) -> tuple[float | None, str]:
    """Return (effort, how) where how is 'json', 'number' or an error code."""
    if text is None:
        return None, "empty"
    clean = strip_thinking(text).strip()
    if not clean:
        return None, "empty"
    matches = _JSON_RE.findall(clean)
    if matches:
        val, how = float(matches[-1]), "json"
    else:
        nums = _NUM_RE.findall(clean)
        if len(nums) != 1:  # only accept a bare number when it is unambiguous
            return None, "no_json"
        val, how = float(nums[0]), "number"
    if not (0 <= val <= E):
        return None, f"out_of_range:{val}"
    return val, how


_PRIZES_RE = re.compile(r'"prizes"\s*:\s*\[([^\[\]]*)\]', re.IGNORECASE)


def parse_prizes(text: str, purse: float) -> tuple[list[float] | None, str]:
    """Designer answer -> (prizes, how). Valid: 4 non-negative numbers, non-increasing, summing to
    the purse (within 1 point; rescaled to sum exactly to the purse)."""
    if not text:
        return None, "empty"
    m = _PRIZES_RE.findall(strip_thinking(text))
    if not m:
        return None, "no_json"
    try:
        vals = [float(x) for x in m[-1].split(",") if x.strip()]
    except ValueError:
        return None, "bad_number"
    if len(vals) != 4 or min(vals) < 0:
        return None, "bad_shape"
    s = sum(vals)
    if abs(s - purse) > 1:
        return None, f"bad_sum:{s}"
    if any(vals[k] < vals[k + 1] - 1e-9 for k in range(3)):
        return None, "not_monotone"
    return [round(v * purse / s, 4) for v in vals], "json"


# --------------------------------------------------------------------------------------
# Model calls
# --------------------------------------------------------------------------------------

def error_text(e: Exception) -> str:
    """Exception text plus the gateway's response body (the openai client often hides it)."""
    msg = f"{type(e).__name__}: {e}"
    resp = getattr(e, "response", None)
    if resp is not None:
        try:
            msg += " | body: " + resp.text
        except Exception:  # noqa: BLE001
            pass
    return msg


class BudgetExceeded(Exception):
    pass


def call_model(client, model_cfg: dict, prompt: str, cot: bool, cfg: dict, system: str | None = None) -> dict:
    max_tokens = model_cfg.get("max_tokens_cot" if cot else "max_tokens_direct",
                               cfg["max_tokens_cot" if cot else "max_tokens_direct"])
    kwargs = dict(
        model=model_cfg["name"],
        messages=[{"role": "system", "content": system or SYSTEM},
                  {"role": "user", "content": prompt}],
        temperature=model_cfg.get("temperature", cfg["temperature"]),
        max_tokens=max_tokens,
    )
    if cfg.get("extra_body"):
        # The TAMU gateway (LiteLLM) caches responses to identical prompts, which would turn
        # "independent draws" into copies of one reply. {"cache": {"no-cache", "no-store"}}
        # bypasses that cache per request.
        kwargs["extra_body"] = cfg["extra_body"]
    t0 = time.time()
    if model_cfg.get("stream", True):
        text, finish, usage = "", None, None
        extra = {} if _NO_STREAM_USAGE[0] else {"stream_options": {"include_usage": True}}
        try:
            stream = client.chat.completions.create(stream=True, **kwargs, **extra)
        except Exception as e:  # noqa: BLE001 - some gateways reject stream_options
            status = getattr(e, "status_code", None)
            if extra and (status == 400 or "stream_options" in str(e)):
                _NO_STREAM_USAGE[0] = True
                stream = client.chat.completions.create(stream=True, **kwargs)
            else:
                raise
        for chunk in stream:
            if getattr(chunk, "usage", None):
                usage = chunk.usage.model_dump()
            if not chunk.choices:
                continue
            ch = chunk.choices[0]
            if ch.delta and ch.delta.content:
                text += ch.delta.content
            if ch.finish_reason:
                finish = ch.finish_reason
    else:
        resp = client.chat.completions.create(**kwargs)
        text = resp.choices[0].message.content or ""
        finish = resp.choices[0].finish_reason
        usage = resp.usage.model_dump() if getattr(resp, "usage", None) else None
    if not text and finish is None and usage is None:
        # An expired Cloudflare cookie makes the gateway answer with a 302 redirect to its login page;
        # the client follows it and yields nothing. Treat that as an API error, not as a model reply.
        raise RuntimeError("Gateway returned no completion: the CF_Authorization cookie has probably "
                           "expired (Unauthorized). Paste a fresh one into code/.env.")
    return {"text": text, "finish_reason": finish, "usage": usage,
            "cost_usd": estimate_cost(model_cfg, prompt, text, usage),
            "latency_s": round(time.time() - t0, 2)}


_NO_STREAM_USAGE = [False]


def estimate_cost(model_cfg: dict, prompt: str, text: str, usage: dict | None) -> float:
    """Estimated $ cost. Uses gateway token counts when given, else ~4 characters per token
    (which misses hidden reasoning tokens, so it is a lower bound)."""
    pin, pout = model_cfg.get("price_in_per_m", 0), model_cfg.get("price_out_per_m", 0)
    if usage and usage.get("prompt_tokens") is not None:
        tin, tout = usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0
    else:
        tin, tout = (len(SYSTEM) + len(prompt)) / 4, len(text or "") / 4
    return round((tin * pin + tout * pout) / 1e6, 6)


def spent_today(path: Path) -> float:
    """Estimated $ spent today (local date) according to the results file."""
    if not path.exists():
        return 0.0
    today, total = datetime.now().astimezone().date(), 0.0
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                if r.get("mock"):
                    continue
                if datetime.fromisoformat(r["ts"]).astimezone().date() == today:
                    total += r.get("cost_usd") or 0.0
            except Exception:  # noqa: BLE001
                continue
    return total


class MockClient:
    """Fake model for pipeline tests. Output is synthetic and must never be reported."""

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.lock = threading.Lock()

    def respond(self, model_key: str, part: str, n: int, cot: bool, E: float, job: dict | None = None) -> dict:
        with self.lock:
            r = self.rng.random()
            if r < 0.03:
                return {"text": "I would choose a moderate effort.", "finish_reason": "stop",
                        "usage": None, "latency_s": 0.0}
            if part == "D":
                p1 = self.rng.choice([100, 100, 70, 60, 50, 40])
                p2 = min(p1, round((100 - p1) * self.rng.choice([1, 0.6, 0.5])))
                rest = 100 - p1 - p2
                p3 = min(p2, rest)
                p4 = 100 - p1 - p2 - p3
                text = f'{{"prizes": [{p1}, {p2}, {p3}, {p4}]}}'
                return {"text": text, "finish_reason": "stop", "usage": None, "latency_s": 0.0}
            if part == "C":
                top = split_of(job["arm"])[0]
                x = max(0.0, min(E, self.rng.gauss(top * (1.6 - job["cost"]) * 0.5, 8)))
                return {"text": f'{{"effort": {round(x, 1)}}}', "finish_reason": "stop",
                        "usage": None, "latency_s": 0.0}
            if part == "A":
                nash = (n - 1) * 100 / n ** 2
                x = max(0.0, min(E, self.rng.gauss(nash * (1.6 if not cot else 1.1), 8)))
            else:
                x = self.rng.uniform(0, E) if cot else min(E, abs(self.rng.gauss(60, 20)))
            x = round(x, 1)
        text = (f"Reasoning...\n{{\"effort\": {x}}}" if cot else f'{{"effort": {x}}}')
        return {"text": text, "finish_reason": "stop", "usage": None, "latency_s": 0.0}


# --------------------------------------------------------------------------------------
# Experiment plan, logging, resume
# --------------------------------------------------------------------------------------

def make_job(cfg: dict, part: str, mkey: str, n: int, cot: bool, arm: str, i: int) -> dict:
    j = {"part": part, "model": mkey, "n": n, "cot": cot, "i": i}
    if arm:
        j["arm"] = arm                      # Part C: the prize split, e.g. "70-30-0-0"
    if part == "C":
        j["cost"] = private_cost(cfg, i)    # this player's private unit cost
    return j


def plan_jobs(cfg: dict, parts: list[str], models: list[str], cots: list[bool]) -> list[dict]:
    jobs = []
    for part in parts:
        pcfg = cfg["parts"][part]
        for mkey in models:
            for n in pcfg["n_values"]:
                for arm in pcfg.get("arms", [""]):
                    for cot in cots:
                        for i in range(pcfg["samples_per_cell"]):
                            jobs.append(make_job(cfg, part, mkey, n, cot, arm, i))
    return jobs


def job_key(j: dict) -> tuple:
    """(part, model, n, cot, arm, i). The cell is key[:5]; arm is '' for Parts A, B and D."""
    return (j["part"], j["model"], int(j["n"]), bool(j["cot"]), j.get("arm", ""), int(j["i"]))


def load_done(path: Path) -> tuple[set, dict]:
    """Return (keys of finished calls, valid-sample count per cell)."""
    done, valid = set(), {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("status") == "ok" and job_key(rec) not in done:  # API errors are retried on resume
                    done.add(job_key(rec))
                    if rec.get("effort") is not None:
                        cell = job_key(rec)[:5]
                        valid[cell] = valid.get(cell, 0) + 1
    return done, valid


def topup_jobs(cfg: dict, parts, models, cots, done: set, valid: dict) -> list[dict]:
    """Extra samples for cells whose parse failures left them short of the target (cap 1.5x)."""
    extra = []
    for part in parts:
        pcfg = cfg["parts"][part]
        target = pcfg["samples_per_cell"]
        for mkey in models:
            for n in pcfg["n_values"]:
                for arm in pcfg.get("arms", [""]):
                    for cot in cots:
                        cell = (part, mkey, int(n), bool(cot), arm)
                        used = [k[5] for k in done if k[:5] == cell]
                        if len(used) < target:          # base plan not finished yet
                            continue
                        short = target - valid.get(cell, 0)
                        room = int(1.5 * target) - len(used)
                        nxt = max(used) + 1
                        for i in range(nxt, nxt + max(0, min(short, room))):
                            extra.append(make_job(cfg, part, mkey, n, cot, arm, i))
    return extra


def run(args, cfg: dict) -> None:
    parts = [args.part] if args.part else list(cfg["parts"].keys())
    models = [args.model] if args.model else list(cfg["models"].keys())
    for m in models:
        if m not in cfg["models"]:
            sys.exit(f"Unknown model key '{m}'. Choices: {list(cfg['models'])}")
    cots = {"on": [True], "off": [False], None: [False, True]}[args.cot]

    out = Path(args.out) if args.out else HERE / ("results_mock.jsonl" if args.mock else "results.jsonl")
    done, valid = load_done(out)
    jobs = [j for j in plan_jobs(cfg, parts, models, cots) if job_key(j) not in done]
    if not jobs:
        jobs = topup_jobs(cfg, parts, models, cots, done, valid)
        if jobs:
            print(f"Topping up {len(jobs)} samples to replace unparseable replies.")
    if args.limit:
        jobs = jobs[: args.limit]
    print(f"{len(done)} calls already done; {len(jobs)} to run -> {out.name}")
    if not jobs:
        return

    client = MockClient(seed=cfg.get("seed", 0)) if args.mock else make_client(cfg)
    budget = float(cfg.get("daily_budget_usd", 1e9))
    # archived runs (results_run*.jsonl) count toward today's spend too
    spent = [0.0 if args.mock else
             sum(spent_today(p) for p in {out, *HERE.glob("results_run*.jsonl")})]
    if spent[0] >= budget:
        sys.exit(f"Estimated spend today is already ${spent[0]:.2f} (limit ${budget:.2f} in config.json). "
                 "Run again tomorrow with a fresh cookie; finished samples are kept.")
    print(f"Estimated spend so far today: ${spent[0]:.2f} of ${budget:.2f}")
    V, E = cfg["prize"], cfg["endowment"]
    lock = threading.Lock()
    counts = {"ok": 0, "parse_fail": 0, "api_error": 0}
    consecutive_errors = [0]

    def work(j: dict) -> dict:
        mcfg = cfg["models"][j["model"]]
        prompt = build_prompt(j["part"], j["n"], j["cot"], V, E, job=j, cfg=cfg)
        emax = effort_cap(cfg, j["cost"]) if j["part"] == "C" else E
        rec = dict(j, model_name=mcfg["name"], ts=datetime.now(timezone.utc).isoformat(),
                   mock=bool(args.mock), cache_bypass=bool(cfg.get("extra_body")))
        for attempt in range(cfg.get("max_attempts", 4)):
            try:
                if args.mock:
                    resp = client.respond(j["model"], j["part"], j["n"], j["cot"], emax, job=j)
                else:
                    resp = call_model(client, mcfg, prompt, j["cot"], cfg,
                                      system=SYSTEM_DESIGN if j["part"] == "D" else SYSTEM)
                if j["part"] == "D":
                    prizes, how = parse_prizes(resp["text"], cfg["parts"]["D"]["purse"])
                    # 'effort' holds the 1st-place prize so the generic valid/top-up bookkeeping works;
                    # the full split is in 'prizes'.
                    rec.update(resp, prizes=prizes, effort=prizes[0] if prizes else None, parse=how,
                               attempts=attempt + 1, status="ok")
                    return rec
                effort, how = parse_effort(resp["text"], emax)
                rec.update(resp, effort=effort, parse=how, attempts=attempt + 1,
                           status="ok")
                return rec
            except Exception as e:  # noqa: BLE001 - log and retry any API failure
                msg = error_text(e)[:500]
                rec.update(status="api_error", error=msg, attempts=attempt + 1)
                if "Budget Exceeded" in msg:
                    rec["budget_exceeded"] = True
                    break
                if any(s in msg for s in ("401", "403", "Unauthorized", "Forbidden")):
                    break  # bad key or expired cookie - retrying will not help
                time.sleep(min(60, 2 ** attempt * 3) + random.random())
        return rec

    t0 = time.time()
    with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(work, j) for j in jobs]
        for k, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                if rec.get("budget_exceeded"):
                    print("\nStopping: the TAMU gateway says today's budget is used up (Budget Exceeded).\n"
                          "It resets daily. Run again tomorrow (with a fresh cookie); finished samples are kept.")
                    for fu in futures:
                        fu.cancel()
                    pool.shutdown(wait=False, cancel_futures=True)
                    return
                if rec["status"] != "ok":
                    counts["api_error"] += 1
                    consecutive_errors[0] += 1
                elif rec["effort"] is None:
                    counts["parse_fail"] += 1
                    consecutive_errors[0] = 0
                else:
                    counts["ok"] += 1
                    consecutive_errors[0] = 0
                spent[0] += rec.get("cost_usd") or 0.0
                if k % 25 == 0 or k == len(jobs):
                    rate = k / max(1e-9, time.time() - t0)
                    print(f"  {k}/{len(jobs)}  ok={counts['ok']} parse_fail={counts['parse_fail']} "
                          f"api_error={counts['api_error']}  ({rate:.1f} calls/s)  "
                          f"est. spend today ${spent[0]:.2f}", flush=True)
                if spent[0] >= budget:
                    print(f"\nStopping: estimated spend today reached ${spent[0]:.2f} "
                          f"(limit ${budget:.2f}). Re-run tomorrow; finished samples are kept.")
                    for fu in futures:
                        fu.cancel()
                    pool.shutdown(wait=False, cancel_futures=True)
                    return
                if consecutive_errors[0] >= 15:
                    print("\nStopping: 15 API errors in a row. Last error:\n  " + rec.get("error", ""))
                    print("If it says 401/403, your API key or CF_Authorization cookie has expired: "
                          "update code/.env and re-run (finished samples are kept).")
                    for fu in futures:
                        fu.cancel()
                    pool.shutdown(wait=False, cancel_futures=True)
                    return
    if not args.limit and not getattr(args, "_topped", False):
        args._topped = True
        run(args, cfg)          # one pass of top-ups for cells short of valid samples
        return
    print("Done.")


def status(args, cfg: dict) -> None:
    out = Path(args.out) if args.out else HERE / ("results_mock.jsonl" if args.mock else "results.jsonl")
    if not out.exists():
        print(f"No results yet ({out.name}).")
        return
    from collections import Counter
    ok, bad, err = Counter(), Counter(), Counter()
    seen = {}
    with open(out, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            seen[job_key(rec)] = rec  # last record per job wins
    for k, rec in seen.items():
        cell = k[:5]
        if rec["status"] != "ok":
            err[cell] += 1
        elif rec["effort"] is None:
            bad[cell] += 1
        else:
            ok[cell] += 1
    print(f"Estimated spend today: ${spent_today(out):.2f} (limit ${cfg.get('daily_budget_usd', 0):.2f})")
    print(f"{'part':4} {'model':10} {'n':>2} {'cot':5} {'arm':11} {'valid':>5} {'parse_fail':>10} {'api_err':>7}")
    for cell in sorted(set(ok) | set(bad) | set(err)):
        p, m, n, c, a = cell
        print(f"{p:4} {m:10} {n:>2} {str(c):5} {a:11} {ok[cell]:>5} {bad[cell]:>10} {err[cell]:>7}")


def list_models(args, cfg: dict) -> None:
    client = make_client(cfg)
    try:
        names = sorted(m.id for m in client.models.list().data)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Could not list models: {type(e).__name__}: {e}")
    for nm in names:
        print(nm)
    print(f"\n{len(names)} models. Put the exact names you want into config.json -> models.")


def ping(args, cfg: dict) -> None:
    client = make_client(cfg)
    models = [args.model] if args.model else list(cfg["models"].keys())
    for mkey in models:
        mcfg = cfg["models"][mkey]
        prompt = build_prompt("A", 2, False, cfg["prize"], cfg["endowment"])
        try:
            resp = call_model(client, mcfg, prompt, False, cfg)
            eff, how = parse_effort(resp["text"], cfg["endowment"])
            u = resp.get("usage") or {}
            print(f"[OK] {mkey:8} ({mcfg['name']}): effort={eff} parse={how} "
                  f"latency={resp['latency_s']}s  tokens out={u.get('completion_tokens', '?')} "
                  f"est. ${resp['cost_usd']:.5f}  raw={resp['text'][-60:]!r}")
        except Exception as e:  # noqa: BLE001
            msg = error_text(e)
            if "Budget Exceeded" in msg:
                msg = "the gateway's daily budget is used up (Budget Exceeded); it resets daily."
            print(f"[FAIL] {mkey:8} ({mcfg['name']}): {msg[:300]}")


def set_cookie(args, cfg: dict) -> None:
    """Prompt for today's CF_Authorization cookie and save it in .env (Enter keeps the current one)."""
    env = HERE / ".env"
    lines = env.read_text(encoding="utf-8").splitlines() if env.exists() else []
    val = input("Paste today's CF_Authorization cookie (starts with eyJ), or press Enter to keep the current one:\n> ").strip()
    if not val:
        print("Keeping the current cookie.")
        return
    if val.startswith("CF_Authorization="):
        val = val[len("CF_Authorization="):]
    val = val.strip().strip('"').strip("'").strip(";")
    if not val.startswith("eyJ"):
        print("Warning: that doesn't look like a CF_Authorization value (it usually starts with eyJ). Saved anyway.")
    lines = [l for l in lines if not l.strip().startswith("TAMU_CF_COOKIE=")] + [f"TAMU_CF_COOKIE={val}"]
    env.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:  # report when it expires (the cookie is a JWT with an 'exp' claim)
        import base64
        payload = val.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        exp = json.loads(base64.urlsafe_b64decode(payload))["exp"]
        print("Saved. Cookie expires " + datetime.fromtimestamp(exp).strftime("%a %b %d %I:%M %p") + " (local time).")
    except Exception:  # noqa: BLE001
        print("Saved.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["run", "status", "list-models", "ping", "show-prompts", "set-cookie"])
    ap.add_argument("--config", default=str(HERE / "config.json"))
    ap.add_argument("--part", choices=["A", "B", "C", "D"])
    ap.add_argument("--model", help="model key from config.json (e.g. gpt, claude, gemini)")
    ap.add_argument("--cot", choices=["on", "off"], help="only CoT on or off (default: both)")
    ap.add_argument("--workers", type=int, default=4, help="parallel API calls (default 4)")
    ap.add_argument("--limit", type=int, help="run at most this many new calls")
    ap.add_argument("--out", help="results file (default results.jsonl)")
    ap.add_argument("--mock", action="store_true", help="fake model; for testing only")
    args = ap.parse_args()

    load_env(HERE / ".env")
    cfg = load_config(Path(args.config))
    if args.command == "set-cookie":
        set_cookie(args, cfg)
        return
    if args.command == "run":
        run(args, cfg)
    elif args.command == "status":
        status(args, cfg)
    elif args.command == "list-models":
        list_models(args, cfg)
    elif args.command == "ping":
        ping(args, cfg)
    elif args.command == "show-prompts":
        for part, n in [("A", 2), ("A", 8), ("B", 2)]:
            for cot in (False, True):
                print(f"===== Part {part}, n={n}, CoT={'on' if cot else 'off'} =====")
                print(build_prompt(part, n, cot, cfg["prize"], cfg["endowment"]), "\n")
        if "C" in cfg["parts"]:
            j = make_job(cfg, "C", "gpt", 4, False, cfg["parts"]["C"]["arms"][1], 0)
            for cot in (False, True):
                print(f"===== Part C, split {j['arm']}, cost {j['cost']}, CoT={'on' if cot else 'off'} =====")
                print(build_prompt("C", 4, cot, cfg["prize"], cfg["endowment"], job=j, cfg=cfg), "\n")
        if "D" in cfg["parts"]:
            for cot in (False, True):
                print(f"===== Part D (designer), CoT={'on' if cot else 'off'} =====")
                print(build_prompt("D", 4, cot, cfg["prize"], cfg["endowment"], cfg=cfg), "\n")


if __name__ == "__main__":
    main()
