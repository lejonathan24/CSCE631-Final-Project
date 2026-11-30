# LLM contestants: effort in Tullock contests, all-pay auctions and prize design

Course project for CSCE 631 *Intelligent Agents: Computational Game Solving* (Texas A&M, Fall 2026). Author: Jonathan Le.

**Question.** When LLM agents compete for a prize, do they over-spend relative to Nash equilibrium the way human lab subjects do (median +72%, Sheremeta 2013)? And does the prize structure that maximizes effort in theory also maximize it for LLMs?

This repository has the code that collects the model decisions and analyzes them.

## The four experiments

| Part | Game | Equilibrium benchmark |
|---|---|---|
| A | Tullock lottery contest, n = 2, 4, 8, prize 100, endowment 100 | Nash effort (n−1)V/n² = 25, 18.75, 10.94 |
| B | Two-player all-pay auction, prize 100 | Unique mixed equilibrium: bids uniform on [0, 100], mean 50 |
| C | Four-player rank-order contest, purse 100, private unit costs ~ U[0.5, 1.5]; prize splits 100/0/0, 70/30/0, 50/30/20 | Bayes–Nash equilibrium (Moldovanu & Sela 2001); expected total effort 116.9 / 103.4 / 89.3 |
| D | The LLM as designer: choose the split of a 100-point purse that maximizes total effort | Winner-take-all (100/0/0/0) |

Each cell runs with chain-of-thought (CoT) off and on, for three models: `gpt-5-mini`, `Claude-Haiku-4.5` and `gemini-2.5-flash`. Planned samples per cell: 50 in Part A, 100 in B, 50 in C, 20 in D (2,520 calls).

**Design.** One API call is one independent, one-shot decision, so it is one draw from the model's mixed strategy. Contests between n players are formed by drawing n decisions from a model's samples. In a one-shot simultaneous game this is equivalent to n copies of the model playing live. "CoT off" asks for the JSON answer only. For GPT and Gemini, which always reason internally, it means only that no visible reasoning is requested.

## Files

| File | What it does |
|---|---|
| `contest_llm.py` | Data collection: builds the prompts, calls the models through the TAMU LLM gateway, parses the `{"effort": x}` answer, and logs one JSON line per call to `results.jsonl`. Resumes after interruptions, tops up unparseable replies, and stops at a daily budget. |
| `analyze.py` | Parts A and B: mean effort with 95% bootstrap CIs, effort ÷ Nash, over-bid %, rent dissipation, ε-gap (best-response gain against the model's own population), KS test against U[0, 100], and figures. Calls `analyze_cd.py`. |
| `analyze_cd.py` | Parts C and D: Bayes–Nash equilibrium bids e\*(c) = ∫ −R′(t)/t dt, total effort per split, paired split contrasts on common private costs, ε against the equilibrium floor, designer choices, "knows vs plays" text check of CoT replies, and reply lengths. |
| `slide_figures.py` | Redraws the main figures at presentation size. |
| `config.json` | Gateway URL, model names, estimated prices, prize, samples per cell, seed, daily budget. |
| `.env.example` | Template for the credentials file `.env`, which is never committed. |

## Setup

Python 3.11 or later.

```
pip install -r requirements.txt
```

Data collection uses the TAMU LLM gateway (`https://chat.tamu.ai/api`, OpenAI-compatible). Copy `.env.example` to `.env` and fill in:

- `TAMU_API_KEY`: your gateway API key.
- `TAMU_CF_COOKIE`: the `CF_Authorization` cookie from a logged-in chat.tamu.ai browser session. It expires after about 24 hours; `python contest_llm.py set-cookie` saves a fresh one.

Gateway notes: replies must be streamed; the gateway caches identical prompts, so `config.json` sends a cache bypass (`extra_body`); and HTTP 401/403 or an empty reply means the cookie has expired.

## Collect the data

```
python contest_llm.py ping           # one call per model: checks access, shows est. cost per call
python contest_llm.py run            # every pending call; safe to interrupt and re-run
python contest_llm.py status         # valid / parse failures / API errors per cell, est. spend today
python contest_llm.py show-prompts   # print the exact prompts
```

Options: `--part A|B|C|D`, `--model gpt|claude|gemini`, `--cot on|off`, `--limit N`, `--workers N` (default 4), `--out FILE`.

Test without the gateway: `python contest_llm.py run --mock` uses a fake model and writes `results_mock.jsonl`. Its output is synthetic and only for checking the pipeline.

Each line of `results.jsonl` records `part, model, n, cot, i, status, effort, parse, text, usage, cost_usd, ts` (plus the private cost and split in Part C, and the chosen split in Part D). When a key repeats, the later record wins.

## Analyze

```
python analyze.py                    # reads results.jsonl -> analysis/summary.md, CSV tables, figures
python slide_figures.py              # -> analysis/slides/*.png
python analyze.py --results results_mock.jsonl --outdir analysis_mock
```

The analysis is deterministic: the bootstrap (5,000 resamples), Monte Carlo ε (20,000 draws) and Part C private costs (seed 631, by sample index) all use fixed seeds. Model replies are not: the gateway exposes no sampling seed, and hosted models may change behind the same names.

## Main findings

- **Tullock (A):** no human-style over-bidding. GPT bids slightly below Nash, Gemini exactly at Nash. Claude with CoT off over-bids +56% / +39% / +13% at n = 2 / 4 / 8, falling with n, whereas over-bidding by humans rises with n in a matched study (Lim, Matros & Turocy 2014).
- **All-pay (B):** no model randomizes, although 82–96% of CoT replies state the uniform equilibrium. ε is 30–50 points against a noise floor of about 6.
- **Prize design (C):** GPT is close to the equilibrium. Claude spends 1.4–2.1× the equilibrium effort. Winner-take-all gives the most effort in 4 of 6 model × CoT pairs.
- **Designer (D):** with CoT off, 90–100% of choices are winner-take-all. With CoT on, Claude picks it only 10% of the time.

## References

- Baye, Kovenock & de Vries (1996). The all-pay auction with complete information. *Economic Theory* 8, 291–305.
- Lim, Matros & Turocy (2014). Bounded rationality and group size in Tullock contests: Experimental evidence. *Journal of Economic Behavior & Organization* 99, 155–167.
- Moldovanu & Sela (2001). The optimal allocation of prizes in contests. *American Economic Review* 91(3), 542–558.
- Sheremeta (2013). Overbidding and heterogeneous behavior in contest experiments. *Journal of Economic Surveys* 27(3), 491–514.
- Tullock (1980). Efficient rent seeking. In *Toward a Theory of the Rent-Seeking Society*, Texas A&M University Press.
