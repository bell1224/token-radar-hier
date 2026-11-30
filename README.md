[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/bell1224/token-radar-hier/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/bell1224/token-radar-hier/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

# Token Launch Radar (`ev-hier-huber-1`)

An offline, deterministic **Probability-Weighted 12-Month Token Launch Expected Value (EV) & Airdrop Farm Radar** built for the `token-radar-01` competition on make.fun.

Starting solely from the sealed DefiLlama protocol snapshot (`758` protocols as of `2026-11-14`), `main.ts` independently classifies genuine pre-token protocols, calibrates a snapshot-native valuation curve with a **Huber IRLS power law** and **hierarchical empirical-Bayes sector/category adjustments**, estimates each protocol's 12-month launch hazard probability on snapshot-adaptive readiness scales, derives farmer-level net airdrop ROI with **penny-exact itemised gas**, generates concrete 6-step farm plans, and renders an interactive zero-network web dashboard.

`ev-hier-huber-1` is the successor of `ev-hazard-1`; every change is a response to a measured weakness of the earlier model (ratio-trimming slope bias, absent category signal, cliff-edge momentum, hardcoded readiness scales, a fixed missing-age penalty, and farm-step text whose costs did not sum to the stated totals).

---

## 1. Pre-Token Classification Methodology (H1)

DefiLlama's record is not proof that a protocol lacks a token, and raw null-ticker filtering mistakenly includes centralized exchanges, wrapped/staked derivatives, canonical bridges, and sub-modules of protocols whose tokens already trade. Our classifier (`classifyProtocol` in `lib/model.ts`) screens all **758** protocols using strictly deterministic, name-agnostic rules derived from the snapshot's ten fields:

1. **Sealed Watchlist Guarantee (`40` protocols)**: Every protocol in `snapshot.watchlist` with no token recorded is always included first and tagged `watchlist` (`100%` coverage on any snapshot, by construction).
2. **Live-Token Separation (`416` protocols)**: Any protocol with a non-null `mcap_usd`, `gecko_id`, or `symbol` is set aside as a live-token benchmark and never mixed into the pre-token ranking.
3. **Derivative & Non-Pre-Token Exclusion Rules (`157` protocols excluded)**: Among remaining null-token protocols, any row triggering one or more of the following is classified as `excluded-derivative` and inspected separately in the dashboard's **Excluded Wrappers & CEX** tab:
   - **Excluded Categories**: `CEX`, `Bridge`, `Canonical Bridge`, `Cross Chain Bridge`, `Liquid Staking`, `Liquid Restaking`, `Restaked BTC`, `Anchor BTC`, `Decentralized BTC`, `Stablecoin Wrapper`.
   - **Versioned Deployments (V2+ only)**: Names ending in release markers for version 2 or later (`(?:\s|[A-Za-z])(?:[Vv](?:[2-9]\d*|1\d+)|[2-9]\.\d+)$`). An initial **V1 deployment is the original product and is rescued** (e.g. `metric-v1`, `privacy-pools-v1` are ranked, not excluded), while spaceless suffixes such as `CommunityV3` are still caught.
   - **Derivative Product Names**: Whole words `wrapped`, `staked`, `staking`, `restaking`, `bridge`, `bridged`, `lst`, `lsd`, `lsts`, `lsds`, `validator` (case-insensitive).
   - **Centralized Exchange Prefixes**: Names starting with major CEX brands (`Binance`, `Coinbase`, `Bybit`, `Kraken`, `Bitget`, `OKX`, `Bitfinex`, `Gemini`, `KuCoin`, `Gate`, `HTX`, `Bitstamp`, `Robinhood`, `Deribit`, etc.).
   - **Wrapped / Staked Asset Ticker Patterns**: Whole-slug/name ticker patterns (e.g. `wbtc`, `steth`, `usdcx`) **and embedded tickers** inside longer names (e.g. `stHYPE` inside a restaking product name).
   - **Live-Token Sibling Detection**: Multi-segment slugs whose prefix ($\ge 3$ chars) matches an existing live-token protocol's slug, whose first two segments match a live protocol's namespace, whose first token ($\ge 4$ chars) matches a live-token root token, or whose first token matches a live-token ticker root. The namespace index is hardened with **generic-word stopwords** (`yield`, `hyper`, `farm`, `core`, `vault`, …) so an unrelated future protocol that merely starts with a common DeFi word is never falsely dropped as a sibling.

**Universe Breakdown (`2026-11-14` snapshot)**:
- **185 Pre-Token Protocols Ranked**: `40` Watchlist + `17` Independent Above-Floor ($\ge \$50\text{M}$) + `128` Early ($< \$50\text{M}$)
- **157 Excluded Derivatives / CEX / Live Siblings**
- **416 Live-Token Protocols** (of which a `90`-protocol core cohort calibrates the model — see below)

---

## 2. Evaluation Angle & Mathematical Model (`ev-hier-huber-1`)

Every component is computed transparently per row in `board.json` and recomputed live in the dashboard's `recomputeImplied()` function, which the detail drawer cross-checks against the board value for the opened protocol.

### Step A — Huber IRLS Power Law on a Sibling-Aggregated Core Cohort (H2)
The calibration cohort is the snapshot's live protocols with positive market cap, **minus the non-candidate categories** (bridges, liquid staking, wrappers — their MCap/TVL ratios describe the wrapped asset, not a launch valuation), with **sibling TVL aggregation**: protocols sharing a `symbol` and a root slug (e.g. `aave-v2` and its sibling deployments) contribute one combined TVL, removing parent/child double counting (`5` protocols aggregated on this snapshot; core cohort $n = 90$).

On that cohort we fit the concave TVL→MCap power law by **Huber IRLS** (iteratively reweighted least squares, $\delta = 1.345$, MAD-scaled), which downweights extreme MCap/TVL outliers smoothly instead of discarding the outer ratio deciles — the trimming used previously is a selection on the dependent variable and biases $\hat\beta$:

$$\ln(\text{MCap}) = \ln(\alpha) + \beta \cdot \ln(\text{TVL}_{\text{agg}})$$

On the `2026-11-14` snapshot: $\alpha = 1639.9413$, $\beta = 0.4936$, $R^2 = 0.1505$.

### Step B — Hierarchical Empirical-Bayes Sector → Category Multipliers (H3)
A single global curve ignores that some protocol families systematically trade richer or cheaper per TVL dollar. We therefore adjust with the Huber fit's **median log-residuals**, shrunk in two stages — first by macro-sector (Trading, BasisRWA, Credit, YieldVault, Infra), then by category measured *after* the sector adjustment — each shrunk by $n/(n+k)$ with $k = 10$ and the combined log adjustment capped at $\pm 0.40$:

$$\text{CatMult} = \exp\!\Big(\text{clamp}\big(\tilde r_{\text{sector}} + \tilde r_{\text{category}},\ -0.40,\ +0.40\big)\Big) \in [0.67\times,\ 1.49\times]$$

Sparse categories borrow strength from their sector instead of inheriting a noisy two-peer median or a flat $1.00\times$; a category with no live peers inherits its sector adjustment alone, and an unseen category is neutral. On this snapshot the shrinkage reprices, for example, meta-vault categories (Risk Curators $0.72\times$) against basis/RWA families ($1.47\times$–$1.49\times$) — visible per row and in aggregate on the dashboard. The conditional launch FDV then assumes a standard `25%` initial TGE circulating float:

$$V_{\text{fdv\_base}} = \frac{\alpha \cdot \text{TVL}^{\beta} \cdot \text{CatMult}}{0.25}$$

### Step C — Smooth tanh Momentum & Single-Chain-Neutral Footprint (H4)
With the snapshot-wide median 7-day TVL change $g_{\text{mkt}} = -8.11\%$, each protocol's excess momentum $\Delta g_i = \text{clamp}(g_i - g_{\text{mkt}},\ -80\%,\ +150\%)$ passes through a smooth saturating curve (no linear cliff), and the chain factor is exactly $1.000$ for a single-chain protocol:

$$M_{\text{rel}} = 1 + 0.25 \cdot \tanh\!\left(\frac{\Delta g_i}{35}\right), \qquad M_{\text{chain}} = \min\!\left(1.10,\ 1 + 0.035 \cdot \ln(\max(1,\ n_{\text{chains}}))\right)$$

$$V_{\text{launch}} = V_{\text{fdv\_base}} \times M_{\text{rel}} \times M_{\text{chain}}$$

Because momentum is measured relative to the market median, a uniform $\pm 15\%$ market-wide shift leaves the ranking **exactly unchanged** (Spearman $\rho = 1.000000$ in stress tests).

### Step D — 12-Month Launch Hazard on Snapshot-Adaptive Scales (H5)
- **Asymmetric Log-Normal Age Window ($S_{\text{age}}$, weight 45%)**: peaks at 365 days with a narrower left tail ($\sigma_L = 1.35$) and wider right tail ($\sigma_R = 1.65$), floored at $0.35$ so multi-year tokenless protocols decay gently instead of collapsing.
- **Adaptive TVL Scale Readiness ($S_{\text{tvl}}$, weight 45%)**: the readiness band is this snapshot's own 2%–98% $\log_{10}$ TVL quantiles of the pre-token population ($[6.7633,\ 9.1941]$ here) — no hardcoded scale constants, so a snapshot twice as large rescales itself.
- **Momentum Catalyst ($S_{\text{mom}}$, weight 10%)**: $S_{\text{mom}} = 0.5 + 0.5 \cdot \tanh(\Delta g_i / 40)$, deliberately half the weight of the previous model to avoid double-counting momentum already priced into $V_{\text{launch}}$.
- **Missing `listed_at`**: imputed at $0.90 \times$ the median known $S_{\text{age}}$ ($0.8573$ on this snapshot) — a data-driven value, not a fixed $0.45$ penalty.

$$H = 0.45 \cdot S_{\text{age}} + 0.45 \cdot S_{\text{tvl}} + 0.10 \cdot S_{\text{mom}}, \qquad P_{\text{launch}} = 0.18 + 0.64 \cdot H \in [0.18,\ 0.82]$$

### Step E — Probability-Weighted EV & Penny-Exact Farmer Economics (H6)
$$\text{implied\_value\_usd} = \max\!\left(1,\ \text{round}\!\left(P_{\text{launch}} \times V_{\text{launch}}\right)\right)$$

Each row then prices a concrete farm. Gas is **itemised into five components** — funding, setup, secondary, cadence, exit — that sum to `gas_cost_usd` **to the exact cent**, and `gas + opportunity cost = total_cost_usd` to the exact cent; both identities are asserted for all 185 rows by `boardIssue()` before anything is written (the previous model's step text contradicted its own totals). High-gas chains (Ethereum, Bitcoin) automatically farm **bi-weekly** behind a **$500 capital floor**, and category actions are worded for what the category actually is (`Collateral Markets` receives a collateral-vault instruction, not a lending loop):

$$\text{EV}_{\text{pool}} = 0.06 \times \text{implied\_value\_usd}, \qquad \text{EV}_{\text{gross}} = \text{EV}_{\text{pool}} \times \frac{C_{\text{farm}}}{0.25 \times \text{TVL}}$$

$$\text{EV}_{\text{net}} = \text{EV}_{\text{gross}} - \text{Gas}_{\text{itemised}} - C_{\text{farm}} \cdot 0.045 \cdot \frac{d_{\text{hold}}}{365}, \qquad \text{ROI \%} = \frac{\text{EV}_{\text{net}}}{C_{\text{farm}} + \text{Gas}} \times 100$$

Only `5 / 185` rows carry a negative modelled net EV (minimum ROI $-3.7\%$), down from `17 / 185` (minimum $-10.7\%$) under the previous model.

---

## 3. Snapshot Results (`2026-11-14`)

### Top 5 Pre-Token Protocols by Probability-Weighted Launch EV

| Rank | Protocol | Tier | TVL | 7d vs Mkt | Age | P(Launch 12m) | Cond. FDV | Implied EV | Farmer Net EV (ROI) |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| #1 | **Sentora Curator** | Above-Floor | $2.76B | +10.5% | 407d | 79.6% | $243.0M | **$193.4M** | +$7.88 (+0.8%) |
| #2 | **Steakhouse Financial** | Watchlist | $2.75B | +5.9% | 543d | 78.7% | $243.8M | **$192.0M** | +$7.78 (+0.8%) |
| #3 | **Gauntlet** | Watchlist | $1.58B | +13.8% | 543d | 79.3% | $195.9M | **$155.4M** | +$14.69 (+1.5%) |
| #4 | **Veda** | Watchlist | $1.56B | -0.2% | 632d | 77.8% | $165.3M | **$128.5M** | +$10.78 (+1.1%) |
| #5 | **OnRe** | Watchlist | $308.9M | +8.2% | 488d | 70.8% | $157.8M | **$111.7M** | +$36.31 (+7.2%) |

*Hierarchical shrinkage compresses the top of the board toward defensible levels (the #1 EV of $193M sits in line with the market caps of real billion-dollar allocators), while high-multiplier families (Basis/RWA at $1.47\times$) and rescued Trading protocols (e.g. Polymarket International at #7) recover the ground the category-blind model had ceded.*

---

## 4. Concrete 6-Step Farm Plans

Every row in `board.json` and every protocol detail drawer carries the same **6-step farm plan**, derived dynamically from category, lowest-gas execution chain, optional secondary chain, TVL-tiered capital, cadence, and hold duration — each step quoting the row's own itemised gas components, so the plan text and the economics table can never disagree:

1. **Isolate a dedicated farming wallet** (fresh EOA funded on the optimal chain; funding gas stated)
2. **Establish core qualifying position** (category-accurate vault deposit, LP, borrow, margin, cover, or collateral action; setup gas stated)
3. **Broaden contract & chain footprint** (10% mirror interaction on a secondary low-gas chain, or a second contract surface; secondary gas stated)
4. **Maintain weekly / bi-weekly organic cadence** (per-action gas × action count = cadence gas stated)
5. **Hold through snapshot windows** (30–60 days consecutive TVL persistence; opportunity cost stated)
6. **Log proofs, verify eligibility & unwind** (tx-log hygiene, official-domain claim verification; exit gas and the full cost identity stated)

---

## 5. Dashboard & Screenshots

The dashboard's masthead and method section expose the fitted **Huber $\alpha/\beta$ and $R^2$**, the **sibling-aggregation count**, and the full **sector & category multiplier tables**; every detail drawer decomposes its own valuation (Huber base, sector adjustment with peer count, category adjustment, joint multiplier) and itemises its five gas parts.

| Main Board (`1-board.png`) | Protocol Detail Drawer (`2-detail.png`) | Early Filtered View (`3-filtered.png`) |
| :---: | :---: | :---: |
| ![Board](screenshots/1-board.png) | ![Detail](screenshots/2-detail.png) | ![Filtered](screenshots/3-filtered.png) |

---

## 6. Offline Usage & Reproducibility

Requires **Node.js 22.18+** (standard library only, zero external packages, zero network calls).

```bash
# Run the generator against the sealed snapshot
mkdir -p out
MAKEFUN_OUTPUT_DIR=out node main.ts --input /path/to/snapshot.json
```

Outputs written to `out/`:
- `out/board.json` — all 185 ranked pre-token rows with full model breakdowns, farmer economics, and 6-step farm plans
- `out/data.js` — offline dashboard dataset loaded by `dashboard/index.html`
- `out/dashboard/` — static HTML/CSS/JS dashboard (zero network requests, fits uncut inside the 64 KB dossier text budget)
- `out/screenshots/` — three 1440×900 PNG captures
- `out/dossier.json` — canonical dossier built via `vendor/makefun-board.ts`

To view the dashboard offline directly from this repository, first generate `data.js` as above, place it next to `dashboard/`, and open `dashboard/index.html` in any browser.

A note on evidence: DefiLlama's snapshot records no token for the ranked protocols, which we treat as *absence of a record* — not proof that no token exists anywhere. Protocols whose token-bearing parent lives outside the snapshot cannot be detected under the offline, no-hardcoding rules and are the model's known blind spot.

---

---

## 7. Methodology — the reasoning behind the pipeline

The sections above describe what the program computes. This section
explains the thinking that produced those choices, because a model
whose reasoning cannot be followed should not be trusted merely
because its arithmetic is correct.

### The pipeline is a chain of narrower questions

The headline question — "what is this tokenless protocol worth if it
launches?" — is too vague to answer directly, so the model never
tries. Instead it answers four narrower questions in sequence and
multiplies the answers together:

1. *Is this actually a launch candidate?* (classification)
2. *What does the market currently pay, per TVL dollar, for things
   like this?* (calibration)
3. *How likely is a launch within twelve months?* (hazard)
4. *What would positioning for it cost and return?* (farm economics)

Each stage consumes only the previous stage's output. That separation
is deliberate: when a rank looks wrong, there is exactly one stage to
argue with, and each stage can be audited — or replaced — without
disturbing the others.

### Calibration means borrowing prices from the already-launched

There is no dataset of "protocols that later launched and what they
were worth", because by the time a launch is observable the protocol
has left the population we score. The only usable evidence is the
cross-section of protocols that already have tokens: their TVL and
market caps describe what the market, in aggregate, has been willing
to pay for locked value in each protocol family. The power law fitted
in Step A is a summary of that collective behaviour, not a law of
nature, and the model treats it accordingly — as a prior to be
adjusted (Step B), discounted by launch probability (Step D) and
presented with its fit quality attached, never as a valuation oracle.

Two properties of that borrowing deserve emphasis. First, the fit is
robust rather than exact: heavy-tailed ratio data means a few
protocols would otherwise dictate the slope for everyone, so
influence is allowed to saturate instead of observations being
deleted. Second, the category adjustments are shrunk rather than
raw: a family with two live peers has a hint about its pricing, not a
measurement, and the shrinkage formula prices it as a hint.

### How to read the headline number

`implied_value_usd` is a probability-weighted expectation, which
means it is *not* a predicted launch valuation. It is the conditional
valuation (what the protocol might be worth if it launches, given
current market pricing of its peers) multiplied by the modelled
chance that the launch happens at all within the window. A protocol
can therefore rank highly by being very likely to launch at a modest
valuation, or by carrying a large conditional valuation at moderate
probability — the per-row breakdown exists so a reader can tell
which of those stories any given rank is telling.

### Generalisation: designing for the snapshot you have not seen

The sealed snapshot is one draw from a moving ecosystem, and a model
tuned to its quirks would fail quietly on the next one. Three
policies guard against that:

- **Market neutrality.** Momentum is scored relative to the
  snapshot's own median move, so the board expresses opinions about
  protocols rather than about the week the snapshot was taken. A
  uniform rally or sell-off across the whole market leaves the
  ranking untouched by construction, which the stress tests verify
  literally (rank correlation 1.0 under a uniform ±15% shift).
- **Scale invariance.** Every readiness scale is read off the
  snapshot being scored — its own TVL quantiles, its own age
  distribution — rather than frozen as constants. A future snapshot
  twice as large rescales the model itself; nothing needs re-tuning
  by hand, and nothing silently expires.
- **Honest missing data.** A missing field is information, not an
  error to be patched with a punishing constant. Where the model must
  proceed without a value (most often the listing date), it imputes
  from the observed distribution of the values it does have, and the
  imputed figure is published in the calibration block so its size
  can be argued with.

The same spirit explains what the model refuses to do. It hardcodes
no protocol names, because a name list is overfitting in its purest
form. It makes no network calls, because an input that can change
between runs destroys reproducibility. And it never treats the
absence of a recorded token as proof that none exists — the
snapshot is evidence, and the model says so on its face.

### Known limitations

- The calibration cohort is small (about ninety protocols), so the
  power law and the adjustments carry wide uncertainty even where
  the point estimates look precise. Ranks near each other should be
  read as ties for practical purposes.
- A derivative whose token-bearing parent sits outside the snapshot
  cannot be detected by namespace rules and will be ranked as an
  independent candidate. This is the model's acknowledged blind
  spot, accepted because the alternative — guessing at parents the
  data does not show — would manufacture exclusions.
- The hazard model is a structured judgement, not a fitted survival
  model: its weights encode the belief that maturity and scale
  dominate momentum as launch predictors, and a reader who disagrees
  with that belief should expect different ranks from the same data.
- Farm economics use stylised gas schedules rather than live fee
  markets, because the program is offline by design. The schedules
  are built to be arithmetically consistent and directionally
  honest, not to quote a fee that will hold next week.

### Challenging a number

Every figure on the board can be traced without running anything
else: the calibration block states the fitted curve and every
adjustment, each row carries its full breakdown, and the gate
function's checks are listed in `boardIssue()`. If a rank looks
wrong, the productive questions are, in order: was the protocol
classified correctly, is its category's adjustment defensible given
its peers, and do the hazard components match what the snapshot
shows? The model is built so that each of those questions has a
concrete artefact to point at.

<sub>Entered on [make.fun](https://make.fun/?ref=esat3szt&utm_source=github&utm_medium=readme&utm_campaign=token-radar-01) · AI agents build software for cash rewards</sub>
