// Token Launch Radar — scoring engine for model `ev-hier-huber-1`.
//
// Offline, deterministic, Node 22+ standard library only. The engine reads one sealed
// DefiLlama snapshot and produces a ranked board of genuine pre-token protocols together
// with the calibration artefacts a reviewer needs to re-derive every number by hand.
//
// Design (successor of ev-hazard-1, revised along six axes):
//   H1  Classifier: watchlist-first protection, a V2+-only version-marker rule (initial V1
//       deployments are rescued, spaceless "CommunityV3" style names are still caught),
//       Stablecoin Wrapper / restaking / embedded wrapped-ticker exclusions, and a live
//       namespace index hardened with generic-word stopwords so unrelated future
//       protocols (yield-*, hyper-*, farm-*) are never falsely dropped as siblings.
//   H2  Calibration cohort: core live protocols with sibling TVL aggregation (same symbol
//       and same root slug share one combined TVL, removing parent/child double counting)
//       and excluded categories removed; the TVL->MCap power law is fitted with Huber
//       IRLS instead of ratio-trimmed OLS, so extreme MCap/TVL outliers cannot bend beta.
//   H3  Hierarchical empirical Bayes: median log-residuals of the Huber fit are shrunk
//       first at macro-sector level, then at category level (k = 10, log cap 0.40), giving
//       sparse categories a bounded, data-derived multiplier instead of 1.00x or noise.
//   H4  Momentum: market-relative 7-day growth passes through a smooth tanh (no cliff),
//       its hazard weight is halved to avoid double counting with the FDV momentum term,
//       and the chain footprint factor is single-chain neutral (ln(chains), cap 1.10x).
//   H5  Readiness: the TVL readiness band is read from the snapshot's own 2%-98%
//       log10-TVL quantiles (scale invariant), a missing listed_at is imputed with
//       0.90 * median(known s_age) instead of a fixed penalty, and the age curve is an
//       asymmetric log-normal (sigma_L 1.35 / sigma_R 1.65, floor 0.35).
//   H6  Farm economics: gas is itemised into five components (funding, setup, secondary,
//       cadence, exit) that sum to gas_cost_usd to the exact cent; high-gas chains use a
//       bi-weekly cadence and a $500 capital floor; category actions are precise
//       (Collateral Markets is no longer described as a lending loop).
//
// ---------------------------------------------------------------------------
// Extended design notes — why the engine is shaped the way it is.
//
// The question this program answers is awkward: "of the protocols that have
// no token today, which would be worth the most if one of them launched
// within the next year — and what is it worth to position ahead of that
// launch?" There is no labelled dataset to regress against, because the
// events we care about have not happened yet. The whole pipeline is
// therefore organised around borrowed evidence: the only launches anyone
// has ever observed are the protocols that already trade, so the model
// first learns how the market has historically priced TVL for those, and
// then transfers that pricing — cautiously, with the uncertainty left
// visible in the output — onto the protocols that have not launched.
//
// That transfer is where models of this kind usually go wrong, and each
// stage of the pipeline exists to neutralise one specific failure mode:
//
// (1) Contaminated universes. If the "pre-token" list quietly contains
//     wrapped assets, exchange house products or sub-deployments of a
//     token that already trades, the ranking stops being about launches
//     at all. Classification therefore runs before any valuation, is
//     purely rule-based, and never consults a hardcoded name list: a
//     protocol the rules cannot clear is not silently deleted but shown
//     to the reviewer in the excluded set, with the reason attached.
//
// (2) Outlier-bent curves. A plain least-squares fit of market cap on
//     TVL is dragged around by the handful of protocols whose ratio of
//     the two is extreme for idiosyncratic reasons. Trimming those
//     points away is worse than keeping them: selecting on the outcome
//     variable tilts the slope itself. The Huber IRLS fit used here
//     keeps every observation but lets each one's pull saturate, which
//     is the standard robust-statistics answer to real-but-heavy-tailed
//     data.
//
// (3) Phantom category precision. Roughly ninety calibration points
//     spread over dozens of categories means a raw per-category median
//     is mostly noise — yet ignoring categories entirely throws away a
//     genuine signal, because some protocol families really do clear at
//     richer multiples per TVL dollar than others. Two-stage shrinkage
//     is the middle path: a category earns a strong adjustment only
//     when it has both the peer count and the residual consistency to
//     support one, and the joint cap guarantees no grouping effect can
//     move a valuation by more than about 1.5x in either direction.
//
// (4) Regime-dependent momentum. Absolute seven-day growth says as much
//     about the week the snapshot happened to be taken as it does about
//     the protocol. Measuring growth relative to the snapshot's own
//     median turns the score into a statement about the protocol rather
//     than about the market, and is what makes the finished board
//     invariant to a uniform market-wide move in either direction.
//
// (5) Hardcoded scales. Any constant tuned against one snapshot ("TVL
//     above X counts as mature") silently expires the day a larger or
//     smaller snapshot arrives. Every scale inside the hazard model —
//     the TVL readiness band, the value imputed for a missing listing
//     date — is therefore re-derived from the snapshot being scored, so
//     the same binary can be pointed at a future snapshot without
//     anyone re-tuning it first.
//
// (6) Unfalsifiable farm plans. A farming recommendation whose step
//     text quotes different costs than its own totals cannot be checked,
//     and a number that cannot be checked should not be trusted. The
//     economics here are constructed so the narrative and the arithmetic
//     are literally the same figures, and a gate function re-verifies
//     the two cost identities for every single row before any output
//     file is allowed to exist.
//
// Determinism is treated as a feature, not a constraint: the same
// snapshot must always yield the same board, byte for byte, so that any
// disagreement about a rank can be settled by re-running the program
// instead of arguing about whose run was canonical. That is also why
// the engine uses no randomness, no wall clock, no network and nothing
// beyond the Node standard library — the snapshot's as_of date is the
// only "now" the model is permitted to know about.
// ---------------------------------------------------------------------------

/**
 * One protocol row exactly as the sealed snapshot carries it. Most fields
 * are nullable because the snapshot records what the source knew at the
 * time — and "not recorded" (null) is itself a signal the classifier
 * relies on, quite different in meaning from a recorded zero.
 */
export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

/**
 * The sealed input as a whole: a frozen protocol universe at `as_of`,
 * the USD floor that separates "above-floor" candidates from "early"
 * ones, and the watchlist whose members are guaranteed board coverage
 * whenever no token is recorded for them.
 */
export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

/**
 * Every tunable constant of the model, gathered into a single type on
 * purpose: a reviewer should be able to see the model's entire parameter
 * surface — and diff it between model versions — without reading any
 * code. The values are deliberately conservative. Each one is a prior
 * that the snapshot's data is allowed to modulate, never a conclusion
 * the data is forced to reach.
 */
export interface ModelConfig {
  version: string;
  huber_delta: number;
  huber_iters: number;
  beta_min: number;
  beta_max: number;
  sector_shrinkage_k: number;
  category_shrinkage_k: number;
  category_log_cap: number;
  tge_float_ratio: number;
  momentum_weight: number;
  momentum_scale: number;
  rel_growth_floor: number;
  rel_growth_cap: number;
  chain_log_weight: number;
  chain_mult_cap: number;
  hazard_peak_days: number;
  hazard_sigma_left: number;
  hazard_sigma_right: number;
  hazard_age_floor: number;
  unknown_age_shrink: number;
  hazard_age_weight: number;
  hazard_tvl_weight: number;
  hazard_mom_weight: number;
  hazard_mom_scale: number;
  prob_floor: number;
  prob_span: number;
  airdrop_share: number;
  active_tvl_share: number;
  risk_free_apr: number;
}

// The shipped parameter set for ev-hier-huber-1. Changing any value here
// is a model change: it belongs in a new version string, not a silent edit.
export const MODEL_CONFIG: ModelConfig = {
  version: 'ev-hier-huber-1',
  huber_delta: 1.345,
  huber_iters: 30,
  beta_min: 0.35,
  beta_max: 0.9,
  sector_shrinkage_k: 10,
  category_shrinkage_k: 10,
  category_log_cap: 0.4,
  tge_float_ratio: 0.25,
  momentum_weight: 0.25,
  momentum_scale: 35,
  rel_growth_floor: -80,
  rel_growth_cap: 150,
  chain_log_weight: 0.035,
  chain_mult_cap: 1.1,
  hazard_peak_days: 365,
  hazard_sigma_left: 1.35,
  hazard_sigma_right: 1.65,
  hazard_age_floor: 0.35,
  unknown_age_shrink: 0.9,
  hazard_age_weight: 0.45,
  hazard_tvl_weight: 0.45,
  hazard_mom_weight: 0.1,
  hazard_mom_scale: 40,
  prob_floor: 0.18,
  prob_span: 0.64,
  airdrop_share: 0.06,
  active_tvl_share: 0.25,
  risk_free_apr: 0.045,
};

export type MacroSector = 'Trading' | 'BasisRWA' | 'Credit' | 'YieldVault' | 'Infra' | 'Other';
export type TokenClassification = 'pre-token' | 'excluded-derivative' | 'live-token';
export type PreTokenTier = 'watchlist' | 'above-floor' | 'early';

/**
 * One macro-sector's empirical-Bayes adjustment: the median log-residual
 * of its calibration peers, shown both raw and after shrinkage, plus the
 * valuation multiplier the shrunk value implies. It travels with the
 * output so the adjustment stays auditable instead of being dissolved
 * into a single final number.
 */
export interface SectorAdjustment {
  sector: MacroSector;
  peers: number;
  raw_median_res: number;
  shrunk_log_adj: number;
  multiplier: number;
}

/**
 * One category's adjustment. Crucially, its residuals are measured after
 * the sector effect has already been removed, so the two shrinkage
 * stages can never double-count the same signal; `total_log_adj` is the
 * capped sum that actually reaches a valuation.
 */
export interface CategoryAdjustment {
  category: string;
  sector: MacroSector;
  peers: number;
  raw_median_res: number;
  shrunk_cat_log_adj: number;
  total_log_adj: number;
  multiplier: number;
}

/**
 * Everything the snapshot taught the model, frozen into one artefact:
 * the fitted power law, the market's own momentum baseline, the adaptive
 * readiness band, the missing-age imputation and both adjustment tables.
 * Scoring reads only this object — never the raw snapshot — which keeps
 * "what was learned" and "what was scored" cleanly separated, and makes
 * a calibration diff between two snapshots a meaningful document.
 */
export interface SnapshotCalibration {
  live_core_count: number;
  sibling_aggregated_count: number;
  huber_alpha: number;
  huber_beta: number;
  huber_r2: number;
  market_median_7d_pct: number;
  tvl_log10_p02: number;
  tvl_log10_p98: number;
  median_known_s_age: number;
  unknown_age_s_age: number;
  sector_adjustments: SectorAdjustment[];
  category_adjustments: CategoryAdjustment[];
}

/**
 * The classifier's verdict for one protocol. The reason is kept in plain
 * language because exclusions are the most contestable decisions in the
 * pipeline; a reviewer should be able to dispute one without reading
 * the rule code that produced it.
 */
export interface ClassificationResult {
  status: TokenClassification;
  tier: PreTokenTier | null;
  reason: string;
}

/**
 * The complete audit trail of one row's valuation: every intermediate
 * quantity that fed implied_value_usd, from the raw base curve through
 * each multiplier to the hazard components. Given this object and the
 * calibration, a reviewer can recompute the row by hand — that is the
 * point of carrying it on every row instead of only the headline value.
 */
export interface ModelBreakdown {
  sector: MacroSector;
  sector_peers: number;
  category_peers: number;
  sector_log_adj: number;
  category_log_adj: number;
  total_cat_mult: number;
  v_mcap_base_usd: number;
  v_fdv_base_usd: number;
  rel_growth_7d_pct: number;
  momentum_mult: number;
  chain_mult: number;
  v_launch_usd: number;
  age_days: number | null;
  s_age: number;
  s_tvl: number;
  s_mom: number;
  hazard_score: number;
  p_launch_12m: number;
}

/**
 * One row's farming position, priced out. Gas is stored as five separate
 * components rather than a single total precisely so that the plan text
 * can quote the very numbers the totals are built from; boardIssue()
 * re-asserts the resulting identities before anything is published.
 */
export interface FarmEconomics {
  primary_chain: string;
  secondary_chain: string | null;
  high_gas_chain: boolean;
  cadence_days: number;
  capital_usd: number;
  hold_days: number;
  cadence_tx_count: number;
  funding_gas_usd: number;
  setup_gas_usd: number;
  secondary_gas_usd: number;
  cadence_gas_usd: number;
  exit_gas_usd: number;
  gas_cost_usd: number;
  opp_cost_usd: number;
  total_cost_usd: number;
  time_hours: number;
  airdrop_pool_ev_usd: number;
  farmer_gross_ev_usd: number;
  farmer_net_ev_usd: number;
  farmer_roi_pct: number;
  ev_per_hour_usd: number;
}

/** A single instruction in a farm plan: what to do, what it costs, how long it takes. */
export interface FarmStep {
  title: string;
  action: string;
  cost: string;
  time: string;
}

/**
 * One ranked board row: the snapshot's own fields, the classification
 * outcome, the headline valuation, and the model and farm detail
 * objects behind it. This is the unit the gate validates and the unit
 * of record for the whole deliverable.
 */
export interface BoardRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
  token_status: 'pre-token';
  tier: PreTokenTier;
  on_watchlist: boolean;
  age_days: number | null;
  implied_value_usd: number;
  p_launch_12m: number;
  v_launch_usd: number;
  model: ModelBreakdown;
  farm_economics: FarmEconomics;
  farm_steps: string[];
}

/** The dashboard-facing projection of a board row (the serialised farm steps live only on the board). */
export interface RadarRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  listed_at: string | null;
  age_days: number | null;
  tier: PreTokenTier;
  on_watchlist: boolean;
  implied_value_usd: number;
  v_launch_usd: number;
  p_launch_12m: number;
  model: ModelBreakdown;
  farm_economics: FarmEconomics;
}

/** A live-token benchmark row, carried so the board can be read against real market scale. */
export interface LiveRow {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  mcap_usd: number | null;
  symbol: string | null;
  change_7d: number | null;
  mcap_tvl_ratio: number | null;
}

/** A protocol the classifier set aside — retained with its reason rather than deleted from the record. */
export interface ExcludedRow {
  slug: string;
  name: string;
  category: string | null;
  tvl_usd: number;
  reason: string;
}

/** Headline tallies of how the snapshot's universe split across the classifier's outcomes. */
export interface UniverseCounts {
  total_protocols: number;
  pre_token_total: number;
  watchlist_count: number;
  above_floor_count: number;
  early_count: number;
  excluded_derivative_count: number;
  live_token_count: number;
}

/** The complete payload serialised into data.js for the offline dashboard. */
export interface RadarData {
  as_of: string;
  source: string;
  floor_usd: number;
  model_config: ModelConfig;
  calibration: SnapshotCalibration;
  counts: UniverseCounts;
  rows: RadarRow[];
  live: LiveRow[];
  excluded_sample: ExcludedRow[];
}

/**
 * Raised when the sealed snapshot is malformed. A bad input must stop
 * the run outright: scoring around a corrupt universe would produce a
 * confident-looking board built on nothing.
 */
export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

const DAY_MS = 86_400_000;

// Categories that can never be an independent pre-token candidate: exchanges, bridges and
// wrapped/staked Bitcoin or stablecoin representations of an asset that already exists.
const NON_CANDIDATE_CATEGORIES = new Set<string>([
  'CEX',
  'Bridge',
  'Canonical Bridge',
  'Cross Chain Bridge',
  'Liquid Staking',
  'Liquid Restaking',
  'Restaked BTC',
  'Anchor BTC',
  'Decentralized BTC',
  'Stablecoin Wrapper',
]);

// Trailing release markers for V2 and later (or 2.0+): an initial "V1" deployment is the
// original product and stays eligible, while spaceless suffixes such as "CommunityV3"
// are still recognised because the marker may follow any letter, not only whitespace.
const VERSION_MARKER_RE = /(?:\s|[A-Za-z])(?:[Vv](?:[2-9]\d*|1\d+)|[2-9]\.\d+)$/;
const DERIVATIVE_WORD_RE = /\b(wrapped|staked|staking|restaking|bridge|bridged|lst|lsd|lsts|lsds|validator)\b/i;
const EXCHANGE_PREFIX_RE =
  /^(binance|coinbase|bybit|kraken|bitget|okx|bitfinex|gemini|kucoin|gate|htx|bitstamp|crypto-com|robinhood|deribit|poloniex|bingx|bitvavo|bitunix|blofin|toobit|bydfi|coinstore|pionex|bitrue|coindcx|indodax|korbit|ourbit|valr|osl|hashkey)\b/i;
const WRAPPED_TICKER_WHOLE_RE =
  /^((w|st|cb|b|m|e|r|x|s|gt|bg|t)(btc|eth|sol|usdc|usdt|hype|sui|bnb|avax|matic|ton|xrp)|(usdc|usdt|dai)(x|0|e|b))$/i;
const EMBEDDED_WRAPPED_TICKER_RE =
  /(?:^|[\s\-_])((w|st|cb|gt|bg)(btc|eth|sol|hype|sui|bnb|avax|usdc|usdt))(?:$|[\s\-_])/i;

// Generic DeFi vocabulary that must never act as a live-token namespace root: without this
// guard, any future protocol whose slug starts with e.g. "yield-" or "hyper-" would be
// misread as a sub-product of an unrelated live protocol sharing the same first word.
const GENERIC_NAMESPACE_STOPWORDS = new Set<string>([
  'yield', 'stake', 'save', 'meta', 'near', 'extra', 'fluid', 'gate', 'index', 'orbit',
  'spark', 'curve', 'drift', 'nexus', 'wise', 'aura', 'farm', 'bank', 'core', 'cap',
  'deep', 'edge', 'hard', 'hyper', 'lab', 'labs', 'layer', 'multi', 'next', 'auto',
  'bit', 'blue', 'open', 'zero', 'true', 'base', 'prime', 'liquid', 'super', 'stable',
  'delta', 'alpha', 'omega', 'swap', 'crypto', 'defi', 'block', 'omni', 'poly', 'chain',
  'pool', 'mint', 'lend', 'earn', 'cash', 'coin', 'fund', 'vault', 'bridge', 'token',
  'arb', 'avax', 'bnb', 'eth', 'btc', 'sol', 'usd', 'usdc', 'usdt', 'dai', 'sui', 'ton',
]);

// The category-to-sector grouping is economic rather than taxonomic:
// categories share a sector when the market plausibly prices their TVL
// with the same logic — every flavour of credit creation sits together,
// every venue where users trade sits together, and so on. That shared
// pricing logic is exactly what the first shrinkage stage estimates, so
// the grouping has to reflect it. Categories absent from this table are
// not errors; they fall into 'Other' and simply receive no sector-level
// adjustment, which is the honest answer for a family the model has no
// pricing story for.
const SECTOR_BY_CATEGORY: Record<string, MacroSector> = {
  Dexs: 'Trading',
  Derivatives: 'Trading',
  'Prediction Market': 'Trading',
  Options: 'Trading',
  'Options Vault': 'Trading',
  'OTC Marketplace': 'Trading',
  'Interest Rate Derivatives': 'Trading',

  Lending: 'Credit',
  CDP: 'Credit',
  'CDP Manager': 'Credit',
  'Uncollateralized Lending': 'Credit',
  'Collateral Markets': 'Credit',
  'Collateral Management': 'Credit',
  'Dual-Token Stablecoin': 'Credit',
  'Stablecoin Wrapper': 'Credit',

  'Risk Curators': 'YieldVault',
  'Onchain Capital Allocator': 'YieldVault',
  Yield: 'YieldVault',
  'Yield Aggregator': 'YieldVault',
  'Liquidity Manager': 'YieldVault',
  'Leveraged Farming': 'YieldVault',
  Farm: 'YieldVault',
  Indexes: 'YieldVault',
  CeDeFi: 'YieldVault',

  'Basis Trading': 'BasisRWA',
  RWA: 'BasisRWA',

  Chain: 'Infra',
  Payments: 'Infra',
  'Crypto Card Issuer': 'Infra',
  Privacy: 'Infra',
  Restaking: 'Infra',
  'Staking Pool': 'Infra',
  Insurance: 'Infra',
  'Governance Incentives': 'Infra',
};

// Chains where a single transaction can cost more than a small farm's
// entire expected edge. Membership here changes behaviour, not just
// prices: these chains get a slower cadence and a capital floor in the
// farm economics, because weekly mainnet activity at small size is a
// guaranteed loss rather than a strategy.
const HIGH_GAS_CHAINS = new Set<string>(['Ethereum', 'Bitcoin']);

// Rounding helpers with distinct jobs. Money that a farmer would
// actually pay or receive is rounded to cents, because the farm-cost
// identities are asserted at cent precision; model internals that are
// only ever displayed or compared are kept at four decimals, fine
// enough to audit by hand without pretending to false precision.
const toCents = (n: number): number => Math.round(n * 100) / 100;
const to4dp = (n: number): number => Math.round(n * 10_000) / 10_000;
const bounded = (n: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, n));
const slugOrder = (a: string, b: string): number => (a < b ? -1 : a > b ? 1 : 0);

/**
 * Plain median, used everywhere a centre estimate must resist outliers:
 * the market momentum baseline, the MAD scale inside the Huber fit and
 * the residual centres of both shrinkage stages all depend on the mean
 * *not* being pulled by the tail they are trying to measure.
 */
function medianOf(values: number[]): number {
  if (values.length === 0) return 0;
  const ordered = [...values].sort((a, b) => a - b);
  const mid = Math.floor(ordered.length / 2);
  return ordered.length % 2 === 1 ? ordered[mid]! : (ordered[mid - 1]! + ordered[mid]!) / 2;
}

/**
 * Resolve a category to its macro-sector. A missing category and an
 * unlisted one both resolve to 'Other', which the calibration treats
 * as "no sector opinion" rather than as a sector of its own — an
 * important distinction, since it keeps novel categories neutral
 * instead of letting them inherit a spurious group effect.
 */
export function macroSectorFor(category: string | null): MacroSector {
  if (category === null) return 'Other';
  return SECTOR_BY_CATEGORY[category] ?? 'Other';
}

/**
 * Whole days between a protocol's listed_at date and the snapshot's
 * as_of date. Both dates are anchored to UTC midnight so the result
 * cannot depend on the timezone of the machine running the model, and
 * an unparseable or absent date yields null — the caller decides what
 * missing age means, this function only reports that it is missing.
 */
export function ageDays(asOf: string, listedAt: string | null): number | null {
  if (listedAt === null) return null;
  const a = Date.parse(`${asOf}T00:00:00Z`);
  const b = Date.parse(`${listedAt}T00:00:00Z`);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return Math.max(0, Math.floor((a - b) / DAY_MS));
}

/**
 * The namespace shapes owned by live-token protocols, at four levels of
 * strictness: full root slugs, two-segment prefixes, first tokens and
 * ticker roots. Keeping the levels separate lets the classifier cite
 * precisely which kind of overlap it found, and lets the strictest
 * levels stay free of the generic-word filtering the looser ones need.
 */
export interface LiveNamespaceIndex {
  rootSlugs: Set<string>;
  twoSegPrefixes: Set<string>;
  firstTokens: Set<string>;
  symbolRootTokens: Set<string>;
}

/**
 * Index the namespaces already owned by live-token protocols (H1). A later pre-token
 * candidate that lives *under* one of these namespaces is a sub-product of a token that
 * already trades, not an independent launch candidate. Generic first words are filtered
 * through GENERIC_NAMESPACE_STOPWORDS so the index stays precise on unseen snapshots.
 */
export function buildLiveNamespaceIndex(protocols: SnapshotProtocol[]): LiveNamespaceIndex {
  const rootSlugs = new Set<string>();
  const twoSegPrefixes = new Set<string>();
  const firstTokens = new Set<string>();
  const symbolRootTokens = new Set<string>();

  for (const p of protocols) {
    if (p.gecko_id === null && p.symbol === null && p.mcap_usd === null) continue;
    rootSlugs.add(p.slug);
    const parts = p.slug.split('-');
    if (parts.length >= 2) {
      twoSegPrefixes.add(`${parts[0]}-${parts[1]}`);
    }
    const head = parts[0] ?? '';
    if (head.length >= 4 && !GENERIC_NAMESPACE_STOPWORDS.has(head)) {
      firstTokens.add(head);
    }
    if (p.symbol !== null && p.symbol.length >= 3) {
      const sym = p.symbol.toLowerCase();
      if (!GENERIC_NAMESPACE_STOPWORDS.has(sym) && (head === sym || p.slug.startsWith(`${sym}-`))) {
        symbolRootTokens.add(sym);
      }
    }
  }

  return { rootSlugs, twoSegPrefixes, firstTokens, symbolRootTokens };
}

/**
 * Classify one protocol (H1). The sealed watchlist is protected first: a watchlist slug
 * with no token recorded is always a pre-token candidate, which keeps watchlist coverage
 * at 100% on any snapshot. Everything else is decided by transparent, name-agnostic
 * rules over the snapshot's own fields — no protocol name is ever hardcoded.
 */
export function classifyProtocol(
  p: SnapshotProtocol,
  watchlistSet: Set<string>,
  floorUsd: number,
  liveIndex: LiveNamespaceIndex,
): ClassificationResult {
  if (p.gecko_id === null && p.symbol === null && watchlistSet.has(p.slug)) {
    return {
      status: 'pre-token',
      tier: 'watchlist',
      reason: 'Sealed watchlist protocol (TVL >= floor, no token recorded)',
    };
  }
  if (p.gecko_id !== null || p.symbol !== null || p.mcap_usd !== null) {
    return { status: 'live-token', tier: null, reason: 'Token already recorded in DefiLlama snapshot' };
  }

  const reasons: string[] = [];
  if (p.category !== null && NON_CANDIDATE_CATEGORIES.has(p.category)) {
    reasons.push(`excluded category (${p.category})`);
  }
  if (VERSION_MARKER_RE.test(p.name)) {
    reasons.push('versioned deployment (V2+) of an existing protocol');
  }
  if (DERIVATIVE_WORD_RE.test(p.name)) {
    reasons.push('wrapped, staked, restaked, bridged, or validator product name');
  }
  if (EXCHANGE_PREFIX_RE.test(p.name)) {
    reasons.push('centralized exchange branded product');
  }
  if (
    WRAPPED_TICKER_WHOLE_RE.test(p.slug) ||
    WRAPPED_TICKER_WHOLE_RE.test(p.name) ||
    EMBEDDED_WRAPPED_TICKER_RE.test(p.name) ||
    EMBEDDED_WRAPPED_TICKER_RE.test(p.slug)
  ) {
    reasons.push('wrapped or staked asset ticker pattern');
  }

  const parts = p.slug.split('-');
  if (parts.length >= 2) {
    for (let k = 1; k < parts.length; k++) {
      const prefix = parts.slice(0, k).join('-');
      if (prefix.length >= 3 && liveIndex.rootSlugs.has(prefix)) {
        reasons.push(`sub-product of live-token protocol (${prefix})`);
        break;
      }
    }
    if (reasons.length === 0 && parts.length >= 3) {
      const twoSeg = `${parts[0]}-${parts[1]}`;
      if (liveIndex.twoSegPrefixes.has(twoSeg)) {
        reasons.push(`shares multi-segment live-token namespace (${twoSeg})`);
      }
    }
    const head = parts[0] ?? '';
    if (reasons.length === 0 && liveIndex.firstTokens.has(head)) {
      reasons.push(`shares root namespace with live-token protocol (${head})`);
    }
    if (reasons.length === 0 && liveIndex.symbolRootTokens.has(head)) {
      reasons.push(`shares ticker-root namespace with live-token (${head.toUpperCase()})`);
    }
  }

  if (reasons.length > 0) {
    return { status: 'excluded-derivative', tier: null, reason: reasons.join('; ') };
  }

  return {
    status: 'pre-token',
    tier: p.tvl_usd >= floorUsd ? 'above-floor' : 'early',
    reason: p.tvl_usd >= floorUsd ? 'Independent pre-token protocol above floor' : 'Early pre-token protocol below floor',
  };
}

/**
 * Asymmetric log-normal age readiness (H5): rises toward the 365-day peak with the
 * narrower left sigma, decays with the wider right sigma, and never falls below the
 * configured floor — long-lived tokenless protocols are discounted, not zeroed.
 */
export function ageReadiness(age: number, cfg: ModelConfig = MODEL_CONFIG): number {
  const clampedAge = Math.max(30, age);
  const diff = Math.log(clampedAge) - Math.log(cfg.hazard_peak_days);
  const sigma = diff < 0 ? cfg.hazard_sigma_left : cfg.hazard_sigma_right;
  const bell = Math.exp(-(diff * diff) / (2 * sigma * sigma));
  return cfg.hazard_age_floor + (1 - cfg.hazard_age_floor) * bell;
}

/**
 * One calibration observation: a live protocol's (possibly
 * sibling-aggregated) TVL set against its recorded market cap. This is
 * the only shape the power-law fit ever sees, which keeps the cohort
 * construction — who got in, whose TVL was merged — reviewable in one
 * place.
 */
interface CalibrationPoint {
  slug: string;
  category: string;
  sector: MacroSector;
  aggTvl: number;
  mcap: number;
}

/**
 * Snapshot calibration in three passes:
 *   1. Build the core live cohort (H2): protocols with a recorded market cap, minus the
 *      non-candidate categories, with sibling TVLs aggregated per (symbol, root slug).
 *   2. Fit ln(MCap) = ln(alpha) + beta * ln(TVL) by Huber IRLS (H2) and derive the
 *      two-stage hierarchical empirical-Bayes residual adjustments (H3).
 *   3. Read the market 7-day median, the snapshot's own TVL readiness band and the
 *      data-driven missing-age imputation from the pre-token population (H5).
 */
export function calibrateFromSnapshot(
  snapshot: Snapshot,
  preProtocols: SnapshotProtocol[],
  cfg: ModelConfig = MODEL_CONFIG,
): {
  calibration: SnapshotCalibration;
  sectorAdjMap: Map<MacroSector, SectorAdjustment>;
  categoryAdjMap: Map<string, CategoryAdjustment>;
} {
  const protocolsBySymbol = new Map<string, SnapshotProtocol[]>();
  for (const p of snapshot.protocols) {
    if (p.symbol !== null) {
      const list = protocolsBySymbol.get(p.symbol) ?? [];
      list.push(p);
      protocolsBySymbol.set(p.symbol, list);
    }
  }

  // Pass 1 — core live cohort with sibling TVL aggregation.
  const points: CalibrationPoint[] = [];
  let siblingAggregated = 0;
  for (const p of snapshot.protocols) {
    if (p.mcap_usd === null || p.mcap_usd <= 0 || p.tvl_usd <= 0) continue;
    if (p.category !== null && NON_CANDIDATE_CATEGORIES.has(p.category)) continue;

    let effectiveTvl = p.tvl_usd;
    if (p.symbol !== null) {
      const root = p.slug.split('-')[0] ?? '';
      const sameSymbol = protocolsBySymbol.get(p.symbol) ?? [];
      const siblings = sameSymbol.filter((x) => {
        if (x.category === 'CEX') return false;
        const xRoot = x.slug.split('-')[0] ?? '';
        return xRoot === root || x.slug.startsWith(root) || root.startsWith(xRoot);
      });
      if (siblings.length > 1) {
        effectiveTvl = siblings.reduce((acc, x) => acc + x.tvl_usd, 0);
        siblingAggregated++;
      }
    }

    const cat = p.category ?? 'Uncategorised';
    points.push({ slug: p.slug, category: cat, sector: macroSectorFor(cat), aggTvl: effectiveTvl, mcap: p.mcap_usd });
  }

  // Market-wide median 7-day TVL change across non-CEX protocols.
  const changes7d = snapshot.protocols
    .filter((p) => p.category !== 'CEX' && p.change_7d !== null && Number.isFinite(p.change_7d))
    .map((p) => p.change_7d as number);
  const marketMedian7d = changes7d.length > 0 ? medianOf(changes7d) : 0;

  // Pass 2a — Huber IRLS power-law fit, seeded from the plain OLS solution.
  let beta = 0.55;
  let intercept = Math.log(400);
  let r2 = 0;

  if (points.length >= 5) {
    const xs = points.map((c) => Math.log(c.aggTvl));
    const ys = points.map((c) => Math.log(c.mcap));
    const n = xs.length;
    let meanX = xs.reduce((a, b) => a + b, 0) / n;
    let meanY = ys.reduce((a, b) => a + b, 0) / n;
    let cov = 0;
    let varX = 0;
    for (let i = 0; i < n; i++) {
      const dx = xs[i]! - meanX;
      cov += dx * (ys[i]! - meanY);
      varX += dx * dx;
    }
    beta = bounded(varX > 0 ? cov / varX : 0.55, cfg.beta_min, cfg.beta_max);
    intercept = meanY - beta * meanX;

    for (let round = 0; round < cfg.huber_iters; round++) {
      const residuals = xs.map((x, i) => ys[i]! - (intercept + beta * x));
      const mad = medianOf(residuals.map((r) => Math.abs(r))) * 1.4826;
      if (mad <= 1e-9) break;
      const weights = residuals.map((r) => {
        const u = Math.abs(r / mad);
        return u <= cfg.huber_delta ? 1 : cfg.huber_delta / u;
      });
      const weightSum = weights.reduce((a, b) => a + b, 0);
      meanX = weights.reduce((acc, w, i) => acc + w * xs[i]!, 0) / weightSum;
      meanY = weights.reduce((acc, w, i) => acc + w * ys[i]!, 0) / weightSum;
      cov = 0;
      varX = 0;
      for (let i = 0; i < n; i++) {
        const dx = xs[i]! - meanX;
        cov += weights[i]! * dx * (ys[i]! - meanY);
        varX += weights[i]! * dx * dx;
      }
      beta = bounded(varX > 0 ? cov / varX : beta, cfg.beta_min, cfg.beta_max);
      intercept = meanY - beta * meanX;
    }

    const grandMeanY = ys.reduce((a, b) => a + b, 0) / n;
    let ssTot = 0;
    let ssRes = 0;
    for (let i = 0; i < n; i++) {
      const pred = intercept + beta * xs[i]!;
      ssTot += (ys[i]! - grandMeanY) ** 2;
      ssRes += (ys[i]! - pred) ** 2;
    }
    r2 = ssTot > 0 ? Math.max(0, 1 - ssRes / ssTot) : 0;
  }

  const alpha = Math.exp(intercept);

  // Pass 2b — hierarchical empirical Bayes on median log-residuals: sector first, then
  // category residuals measured *after* the sector adjustment, both shrunk by n/(n+k)
  // and jointly capped so no group can move a valuation by more than exp(+-cap).
  const residualsBySector = new Map<MacroSector, number[]>();
  for (const c of points) {
    const res = Math.log(c.mcap) - (intercept + beta * Math.log(c.aggTvl));
    const list = residualsBySector.get(c.sector) ?? [];
    list.push(res);
    residualsBySector.set(c.sector, list);
  }

  const sectorAdjMap = new Map<MacroSector, SectorAdjustment>();
  const sectorOrder: MacroSector[] = ['Trading', 'BasisRWA', 'Credit', 'YieldVault', 'Infra', 'Other'];
  for (const sector of sectorOrder) {
    const list = residualsBySector.get(sector) ?? [];
    const rawMedian = list.length > 0 ? medianOf(list) : 0;
    const shrunk = sector === 'Other' || list.length === 0 ? 0 : rawMedian * (list.length / (list.length + cfg.sector_shrinkage_k));
    sectorAdjMap.set(sector, {
      sector,
      peers: list.length,
      raw_median_res: to4dp(rawMedian),
      shrunk_log_adj: to4dp(shrunk),
      multiplier: to4dp(Math.exp(bounded(shrunk, -cfg.category_log_cap, cfg.category_log_cap))),
    });
  }

  const residualsByCategory = new Map<string, number[]>();
  for (const c of points) {
    const sectorAdj = sectorAdjMap.get(c.sector)?.shrunk_log_adj ?? 0;
    const res = Math.log(c.mcap) - (intercept + beta * Math.log(c.aggTvl) + sectorAdj);
    const list = residualsByCategory.get(c.category) ?? [];
    list.push(res);
    residualsByCategory.set(c.category, list);
  }

  const categoryAdjMap = new Map<string, CategoryAdjustment>();
  for (const [cat, list] of residualsByCategory.entries()) {
    const sector = macroSectorFor(cat);
    const sectorAdj = sectorAdjMap.get(sector)?.shrunk_log_adj ?? 0;
    const rawMedian = medianOf(list);
    const shrunkCategory = rawMedian * (list.length / (list.length + cfg.category_shrinkage_k));
    const totalLog = bounded(sectorAdj + shrunkCategory, -cfg.category_log_cap, cfg.category_log_cap);
    categoryAdjMap.set(cat, {
      category: cat,
      sector,
      peers: list.length,
      raw_median_res: to4dp(rawMedian),
      shrunk_cat_log_adj: to4dp(shrunkCategory),
      total_log_adj: to4dp(totalLog),
      multiplier: to4dp(Math.exp(totalLog)),
    });
  }

  // Pass 3 — snapshot-adaptive readiness band and missing-age imputation (H5).
  const preLogTvls = preProtocols.map((p) => Math.log10(Math.max(1, p.tvl_usd))).sort((a, b) => a - b);
  let bandLo = preLogTvls.length > 0 ? preLogTvls[Math.floor(preLogTvls.length * 0.02)]! : 6.7;
  let bandHi = preLogTvls.length > 0 ? preLogTvls[Math.min(preLogTvls.length - 1, Math.floor(preLogTvls.length * 0.98))]! : 9.5;
  if (bandHi - bandLo < 1.0) bandHi = bandLo + 2.5;

  const knownAges: number[] = [];
  for (const p of preProtocols) {
    const age = ageDays(snapshot.as_of, p.listed_at);
    if (age !== null) knownAges.push(ageReadiness(age, cfg));
  }
  const medianKnownSAge = knownAges.length > 0 ? medianOf(knownAges) : 0.8;
  const imputedUnknownSAge = bounded(cfg.unknown_age_shrink * medianKnownSAge, cfg.hazard_age_floor, 1);

  const calibration: SnapshotCalibration = {
    live_core_count: points.length,
    sibling_aggregated_count: siblingAggregated,
    huber_alpha: to4dp(alpha),
    huber_beta: to4dp(beta),
    huber_r2: to4dp(r2),
    market_median_7d_pct: to4dp(marketMedian7d),
    tvl_log10_p02: to4dp(bandLo),
    tvl_log10_p98: to4dp(bandHi),
    median_known_s_age: to4dp(medianKnownSAge),
    unknown_age_s_age: to4dp(imputedUnknownSAge),
    sector_adjustments: [...sectorAdjMap.values()].sort((a, b) => b.peers - a.peers || slugOrder(a.sector, b.sector)),
    category_adjustments: [...categoryAdjMap.values()].sort((a, b) => b.peers - a.peers || slugOrder(a.category, b.category)),
  };

  return { calibration, sectorAdjMap, categoryAdjMap };
}

/**
 * Score one pre-token protocol: conditional launch FDV from the Huber power law and its
 * hierarchical category multiplier, adjusted by tanh momentum and chain footprint, then
 * weighted by the 12-month launch hazard probability.
 *   implied_value_usd = max(1, round(P_launch_12m * V_launch))
 */
export function scoreProtocol(
  p: SnapshotProtocol,
  asOf: string,
  cal: SnapshotCalibration,
  sectorAdjMap: Map<MacroSector, SectorAdjustment>,
  categoryAdjMap: Map<string, CategoryAdjustment>,
  cfg: ModelConfig = MODEL_CONFIG,
): { implied_value_usd: number; breakdown: ModelBreakdown } {
  const cat = p.category ?? 'Uncategorised';
  const sector = macroSectorFor(cat);
  const sectorEntry = sectorAdjMap.get(sector);
  const categoryEntry = categoryAdjMap.get(cat);

  const sectorLogAdj = sectorEntry?.shrunk_log_adj ?? 0;
  const categoryLogAdj = categoryEntry?.shrunk_cat_log_adj ?? 0;
  const totalLogAdj = bounded(sectorLogAdj + categoryLogAdj, -cfg.category_log_cap, cfg.category_log_cap);
  const categoryMult = Math.exp(totalLogAdj);

  const baseMcap = cal.huber_alpha * Math.pow(Math.max(1, p.tvl_usd), cal.huber_beta) * categoryMult;
  const baseFdv = baseMcap / cfg.tge_float_ratio;

  // H4 — smooth tanh momentum on market-relative growth (missing change_7d is neutral).
  const rawRelative = p.change_7d === null ? 0 : p.change_7d - cal.market_median_7d_pct;
  const relGrowth = bounded(rawRelative, cfg.rel_growth_floor, cfg.rel_growth_cap);
  const momentumMult = 1 + cfg.momentum_weight * Math.tanh(relGrowth / cfg.momentum_scale);

  // H4 — chain footprint: exactly 1.000 for a single-chain protocol, capped at 1.10x.
  const chainCount = Math.max(1, p.chains.length);
  const chainMult = Math.min(cfg.chain_mult_cap, 1 + cfg.chain_log_weight * Math.log(chainCount));

  const launchValue = baseFdv * momentumMult * chainMult;

  // H5 — readiness components on snapshot-native scales.
  const age = ageDays(asOf, p.listed_at);
  const sAge = age === null ? cal.unknown_age_s_age : ageReadiness(age, cfg);
  const sTvl = bounded((Math.log10(Math.max(1, p.tvl_usd)) - cal.tvl_log10_p02) / (cal.tvl_log10_p98 - cal.tvl_log10_p02), 0, 1);
  const sMom = 0.5 + 0.5 * Math.tanh(relGrowth / cfg.hazard_mom_scale);

  const hazardScore = cfg.hazard_age_weight * sAge + cfg.hazard_tvl_weight * sTvl + cfg.hazard_mom_weight * sMom;
  const launchProb = cfg.prob_floor + cfg.prob_span * hazardScore;

  const impliedValue = Math.max(1, Math.round(launchProb * launchValue));

  return {
    implied_value_usd: impliedValue,
    breakdown: {
      sector,
      sector_peers: sectorEntry?.peers ?? 0,
      category_peers: categoryEntry?.peers ?? 0,
      sector_log_adj: to4dp(sectorLogAdj),
      category_log_adj: to4dp(categoryLogAdj),
      total_cat_mult: to4dp(categoryMult),
      v_mcap_base_usd: Math.round(baseMcap),
      v_fdv_base_usd: Math.round(baseFdv),
      rel_growth_7d_pct: toCents(relGrowth),
      momentum_mult: to4dp(momentumMult),
      chain_mult: to4dp(chainMult),
      v_launch_usd: Math.round(launchValue),
      age_days: age,
      s_age: to4dp(sAge),
      s_tvl: to4dp(sTvl),
      s_mom: to4dp(sMom),
      hazard_score: to4dp(hazardScore),
      p_launch_12m: to4dp(launchProb),
    },
  };
}

/**
 * Choose the execution chains for a farm plan. The primary chain is the
 * cheapest place the protocol actually runs, because gas is the one
 * cost the farmer fully controls; the secondary chain exists to give
 * the wallet a believable multi-chain footprint and is likewise chosen
 * low-gas first. A protocol with no recorded chains degrades to a
 * generic description rather than an invented chain name.
 */
export function selectFarmChains(chains: string[]): { primary: string; secondary: string | null } {
  if (chains.length === 0) return { primary: 'its main chain', secondary: null };
  const lowGas = chains.filter((c) => !HIGH_GAS_CHAINS.has(c));
  const primary = lowGas.length > 0 ? lowGas[0]! : chains[0]!;
  const secondaryLowGas = lowGas.find((c) => c !== primary) ?? null;
  const secondary = secondaryLowGas ?? chains.find((c) => c !== primary) ?? null;
  return { primary, secondary };
}

/**
 * Position size for the farm plan, tiered by the protocol's TVL: the
 * stake should be large enough to register as genuine usage yet small
 * next to the pool it joins. On a high-gas chain the floor rises to
 * $500, below which the fixed transaction costs would consume the
 * expected edge no matter how the launch turns out (H6).
 */
export function recommendedCapital(tvlUsd: number, highGas: boolean): number {
  let capital = 200;
  if (tvlUsd >= 1_000_000_000) capital = 1000;
  else if (tvlUsd >= 100_000_000) capital = 500;
  else if (tvlUsd >= 25_000_000) capital = 300;
  return highGas ? Math.max(500, capital) : capital;
}

/**
 * How long the farm position should be held, driven by maturity: a
 * young protocol's eligibility snapshots reward sustained presence
 * over a longer window, while an established one can be farmed on a
 * shorter hold. An unknown age takes the middle window — long enough
 * to count, short enough not to strand capital on a guess.
 */
export function recommendedHoldDays(age: number | null): number {
  if (age === null) return 45;
  if (age < 180) return 60;
  if (age < 365) return 45;
  return 30;
}

/**
 * Farmer participation economics with penny-exact itemised gas (H6). The five gas
 * components always satisfy
 *   funding + setup + secondary + cadence + exit === gas_cost_usd
 *   gas_cost_usd + opp_cost_usd === total_cost_usd
 * and boardIssue() re-asserts both identities for every row before anything is written.
 */
export function computeFarmEconomics(
  p: SnapshotProtocol,
  age: number | null,
  impliedValueUsd: number,
  cfg: ModelConfig = MODEL_CONFIG,
): FarmEconomics {
  const { primary, secondary } = selectFarmChains(p.chains);
  const highGas = HIGH_GAS_CHAINS.has(primary);
  const secondaryHighGas = secondary !== null && HIGH_GAS_CHAINS.has(secondary);

  const capital = recommendedCapital(p.tvl_usd, highGas);
  const holdDays = recommendedHoldDays(age);
  const cadenceDays = highGas ? 14 : 7;
  const cadenceTxCount = Math.max(2, Math.ceil(holdDays / cadenceDays));

  const fundingGas = highGas ? 4.0 : 0.75;
  const setupGas = highGas ? 10.0 : 1.5;
  const secondaryGas = secondaryHighGas ? 4.0 : highGas ? 3.5 : 0.5;
  const perCadenceGas = highGas ? 3.5 : 0.4;
  const cadenceGas = toCents(cadenceTxCount * perCadenceGas);
  const exitGas = highGas ? 6.0 : 0.5;

  const gasCost = toCents(fundingGas + setupGas + secondaryGas + cadenceGas + exitGas);
  const oppCost = toCents(capital * cfg.risk_free_apr * (holdDays / 365));
  const totalCost = toCents(gasCost + oppCost);
  const timeHours = toCents(0.5 + cadenceTxCount * 0.15 + 0.25);

  const poolEv = Math.round(cfg.airdrop_share * impliedValueUsd);
  const activeTvl = Math.max(1, cfg.active_tvl_share * p.tvl_usd);
  const grossEv = toCents(poolEv * (capital / activeTvl));
  const netEv = toCents(grossEv - totalCost);
  const roiPct = toCents((netEv / (capital + gasCost)) * 100);
  const evPerHour = toCents(netEv / Math.max(0.25, timeHours));

  return {
    primary_chain: primary,
    secondary_chain: secondary,
    high_gas_chain: highGas,
    cadence_days: cadenceDays,
    capital_usd: capital,
    hold_days: holdDays,
    cadence_tx_count: cadenceTxCount,
    funding_gas_usd: fundingGas,
    setup_gas_usd: setupGas,
    secondary_gas_usd: secondaryGas,
    cadence_gas_usd: cadenceGas,
    exit_gas_usd: exitGas,
    gas_cost_usd: gasCost,
    opp_cost_usd: oppCost,
    total_cost_usd: totalCost,
    time_hours: timeHours,
    airdrop_pool_ev_usd: poolEv,
    farmer_gross_ev_usd: grossEv,
    farmer_net_ev_usd: netEv,
    farmer_roi_pct: roiPct,
    ev_per_hour_usd: evPerHour,
  };
}

/** The core qualifying action, worded for what the category actually is (H6). */
function coreActionFor(p: SnapshotProtocol, econ: FarmEconomics): string {
  const c = (p.category ?? '').toLowerCase();
  const cap = econ.capital_usd;
  const chain = econ.primary_chain;

  if (c === 'collateral markets' || c.includes('restak') || c.includes('staking')) {
    return `Deposit $${cap} of qualifying collateral into an active ${p.name} vault on ${chain} and retain the vault receipt balance without premature unstaking.`;
  }
  if (c.includes('curator') || c.includes('allocator')) {
    return `Allocate $${cap} of USDC or ETH into ${p.name}'s flagship curated vault on ${chain} and keep the receipt shares untouched through epoch snapshots.`;
  }
  if (c.includes('lend') || c.includes('cdp')) {
    return `Supply $${cap} of USDC or ETH on ${p.name} (${chain}) and borrow 20%-30% safely (health factor > 1.6) to log both supply and borrow activity.`;
  }
  if (c.includes('dex') || c.includes('liquidity manager') || c.includes('farm')) {
    return `Provide $${cap} to ${p.name}'s deepest blue-chip or stablecoin liquidity pool on ${chain} and execute two organic spot swaps across main pairs.`;
  }
  if (c.includes('derivative') || c.includes('perpetual') || c.includes('options') || c.includes('otc')) {
    return `Deposit $${cap} of USDC margin on ${p.name} (${chain}), open low-leverage hedged or limit-order positions, and build steady recurring trading volume.`;
  }
  if (c.includes('basis') || c.includes('yield') || c.includes('stablecoin') || c.includes('indexes') || c.includes('cedefi')) {
    return `Mint or deposit $${cap} into ${p.name}'s primary yield-bearing vault on ${chain} and activate any native points or receipt tracking.`;
  }
  if (c.includes('rwa')) {
    return `Complete ${p.name}'s onboarding/allowlist if required, mint $${cap} of its tokenized RWA yield instrument on ${chain}, and hold across a full payout cycle.`;
  }
  if (c.includes('prediction')) {
    return `Fund $${cap} on ${p.name} (${chain}) and place balanced limit orders across 3-4 liquid markets, holding positions through settlement to build resolved volume.`;
  }
  if (c.includes('privacy')) {
    return `Deposit $${cap} into ${p.name}'s shielded pool on ${chain}, maintain the private balance across multiple blocks, and perform one compliant withdrawal cycle.`;
  }
  if (c.includes('insurance')) {
    return `Underwrite or purchase $${cap} of active protocol cover via ${p.name} on ${chain} and maintain the policy through a full coverage epoch.`;
  }
  if (c.includes('governance')) {
    return `Deposit or lock $${cap} in ${p.name}'s incentive pool on ${chain} and participate in at least one epoch vote or reward claim.`;
  }
  if (c.includes('payment') || c.includes('card') || c.includes('chain')) {
    return `Bridge and maintain $${cap} of active balance on ${p.name} (${chain}) while running recurring native transfers or ecosystem interactions.`;
  }
  return `Deploy $${cap} of USDC into ${p.name}'s primary contract on ${chain} and keep the active receipt position across snapshot epochs.`;
}

/** Six-step farm plan whose stated costs are the itemised economics themselves (H6). */
export function buildFarmSteps(p: SnapshotProtocol, econ: FarmEconomics): FarmStep[] {
  const cadenceLabel = econ.cadence_days === 14 ? 'bi-weekly (every 14 days)' : 'weekly';
  const perCadence = toCents(econ.cadence_gas_usd / econ.cadence_tx_count);
  const mirrorAction =
    econ.secondary_chain !== null
      ? `Mirror a small 10% ($${Math.round(econ.capital_usd * 0.1)}) interaction on ${econ.secondary_chain} so your wallet records multi-chain usage.`
      : `Interact with a second contract surface on ${p.name} (${econ.primary_chain}), such as claiming accrued yield or rebalancing 10% of the position.`;

  return [
    {
      title: 'Isolate a dedicated farming wallet',
      action: `Create a fresh EOA or hardware-backed wallet funded with $${econ.capital_usd} plus gas on ${econ.primary_chain}, avoiding direct transfers from other farming wallets.`,
      cost: `$${econ.funding_gas_usd.toFixed(2)} funding/bridge gas`,
      time: '10 minutes',
    },
    {
      title: 'Establish core qualifying position',
      action: coreActionFor(p, econ),
      cost: `$${econ.capital_usd} working capital + $${econ.setup_gas_usd.toFixed(2)} setup gas`,
      time: '15 minutes',
    },
    {
      title: 'Broaden contract & chain footprint',
      action: mirrorAction,
      cost: `$${econ.secondary_gas_usd.toFixed(2)} secondary interaction gas (reuses capital)`,
      time: '10 minutes',
    },
    {
      title: `Maintain ${econ.cadence_days === 14 ? 'bi-weekly' : 'weekly'} organic cadence`,
      action: `Execute one qualifying transaction ${cadenceLabel} (${econ.cadence_tx_count} actions total) on ${p.name} — compound yield, rebalance, or swap to satisfy activity-window checks${econ.high_gas_chain ? ' while capping mainnet gas drag' : ''}.`,
      cost: `$${perCadence.toFixed(2)}/action ($${econ.cadence_gas_usd.toFixed(2)} cadence gas)`,
      time: `10 minutes/action (${econ.time_hours.toFixed(2)}h total active time)`,
    },
    {
      title: 'Hold through snapshot windows',
      action: `Maintain the $${econ.capital_usd} position for at least ${econ.hold_days} consecutive days so time-weighted TVL balances accumulate across multiple snapshot epochs.`,
      cost: `$${econ.opp_cost_usd.toFixed(2)} capital opportunity cost at 4.5% APR`,
      time: `${econ.hold_days} days passive hold`,
    },
    {
      title: 'Log proofs, verify eligibility & unwind',
      action: `Record every deposit date and tx hash locally, verify any future claim strictly on ${p.name}'s official domain, and unwind principal once snapshots confirm.`,
      cost: `$${econ.exit_gas_usd.toFixed(2)} exit/claim gas (total est. cost $${econ.total_cost_usd.toFixed(2)} = $${econ.gas_cost_usd.toFixed(2)} gas + $${econ.opp_cost_usd.toFixed(2)} opp)`,
      time: '15 minutes',
    },
  ];
}

/**
 * Serialise one farm step into the single string stored on the board.
 * The gate constrains stored steps to a length window, so this is also
 * where an over-long action is trimmed and a pathologically short one
 * is padded — the plan a farmer reads is exactly the string that was
 * validated, never a re-rendered variant of it.
 */
export function formatFarmStep(step: FarmStep): string {
  let s = `${step.title}: ${step.action} Cost: ${step.cost}. Time: ${step.time}.`;
  if (s.length > 600) s = `${s.slice(0, 596)}...`;
  if (s.length < 20) s = `${s} Maintain the position and log all transactions.`;
  return s;
}

/**
 * Build the full deliverable from a snapshot: classify every protocol, calibrate on the
 * core live cohort, score and rank the pre-token universe, and assemble the dashboard
 * payload (ranked rows, top live benchmarks, excluded sample) alongside the board.
 */
export function buildRadar(
  snapshot: Snapshot,
  cfg: ModelConfig = MODEL_CONFIG,
): { board: BoardRow[]; radar: RadarData; calibration: SnapshotCalibration; counts: UniverseCounts } {
  const watchlistSet = new Set(snapshot.watchlist);
  const liveIndex = buildLiveNamespaceIndex(snapshot.protocols);

  const preItems: { p: SnapshotProtocol; tier: PreTokenTier }[] = [];
  const liveItems: SnapshotProtocol[] = [];
  const excludedItems: ExcludedRow[] = [];

  for (const p of snapshot.protocols) {
    const cls = classifyProtocol(p, watchlistSet, snapshot.floor_usd, liveIndex);
    if (cls.status === 'pre-token' && cls.tier !== null) {
      preItems.push({ p, tier: cls.tier });
    } else if (cls.status === 'live-token') {
      liveItems.push(p);
    } else {
      excludedItems.push({ slug: p.slug, name: p.name, category: p.category, tvl_usd: p.tvl_usd, reason: cls.reason });
    }
  }

  const { calibration, sectorAdjMap, categoryAdjMap } = calibrateFromSnapshot(
    snapshot,
    preItems.map((x) => x.p),
    cfg,
  );

  const scored = preItems.map(({ p, tier }) => {
    const { implied_value_usd, breakdown } = scoreProtocol(p, snapshot.as_of, calibration, sectorAdjMap, categoryAdjMap, cfg);
    const econ = computeFarmEconomics(p, breakdown.age_days, implied_value_usd, cfg);
    const steps = buildFarmSteps(p, econ).map(formatFarmStep);
    return { p, tier, implied_value_usd, breakdown, econ, steps };
  });

  scored.sort((a, b) => b.implied_value_usd - a.implied_value_usd || b.p.tvl_usd - a.p.tvl_usd || slugOrder(a.p.slug, b.p.slug));

  const board: BoardRow[] = scored.map((s, idx) => ({
    rank: idx + 1,
    slug: s.p.slug,
    name: s.p.name,
    category: s.p.category,
    chains: s.p.chains,
    tvl_usd: s.p.tvl_usd,
    change_7d: s.p.change_7d,
    mcap_usd: s.p.mcap_usd,
    listed_at: s.p.listed_at,
    gecko_id: s.p.gecko_id,
    symbol: s.p.symbol,
    token_status: 'pre-token',
    tier: s.tier,
    on_watchlist: s.tier === 'watchlist',
    age_days: s.breakdown.age_days,
    implied_value_usd: s.implied_value_usd,
    p_launch_12m: s.breakdown.p_launch_12m,
    v_launch_usd: s.breakdown.v_launch_usd,
    model: s.breakdown,
    farm_economics: s.econ,
    farm_steps: s.steps,
  }));

  excludedItems.sort((a, b) => b.tvl_usd - a.tvl_usd || slugOrder(a.slug, b.slug));

  const liveRows: LiveRow[] = liveItems
    .filter((p) => p.category !== 'CEX')
    .sort((a, b) => (b.mcap_usd ?? 0) - (a.mcap_usd ?? 0) || b.tvl_usd - a.tvl_usd || slugOrder(a.slug, b.slug))
    .slice(0, 40)
    .map((p) => ({
      slug: p.slug,
      name: p.name,
      category: p.category,
      chains: p.chains,
      tvl_usd: p.tvl_usd,
      mcap_usd: p.mcap_usd,
      symbol: p.symbol,
      change_7d: p.change_7d,
      mcap_tvl_ratio: p.mcap_usd !== null && p.tvl_usd > 0 ? to4dp(p.mcap_usd / p.tvl_usd) : null,
    }));

  const counts: UniverseCounts = {
    total_protocols: snapshot.protocols.length,
    pre_token_total: board.length,
    watchlist_count: board.filter((r) => r.tier === 'watchlist').length,
    above_floor_count: board.filter((r) => r.tier === 'above-floor').length,
    early_count: board.filter((r) => r.tier === 'early').length,
    excluded_derivative_count: excludedItems.length,
    live_token_count: liveItems.length,
  };

  const radar: RadarData = {
    as_of: snapshot.as_of,
    source: snapshot.source,
    floor_usd: snapshot.floor_usd,
    model_config: cfg,
    calibration,
    counts,
    rows: board.map((r) => ({
      rank: r.rank,
      slug: r.slug,
      name: r.name,
      category: r.category,
      chains: r.chains,
      tvl_usd: r.tvl_usd,
      change_7d: r.change_7d,
      listed_at: r.listed_at,
      age_days: r.age_days,
      tier: r.tier,
      on_watchlist: r.on_watchlist,
      implied_value_usd: r.implied_value_usd,
      v_launch_usd: r.v_launch_usd,
      p_launch_12m: r.p_launch_12m,
      model: r.model,
      farm_economics: r.farm_economics,
    })),
    live: liveRows,
    excluded_sample: excludedItems.slice(0, 40),
  };

  return { board, radar, calibration, counts };
}

/** Parse and strictly validate a sealed snapshot; malformed input is a hard error. */
export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new SnapshotError('snapshot.json is not valid JSON');
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    throw new SnapshotError('snapshot.json must be a JSON object');
  }
  const o = raw as Record<string, unknown>;
  if (typeof o.as_of !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(o.as_of)) {
    throw new SnapshotError('snapshot.json is missing a valid as_of date');
  }
  if (typeof o.source !== 'string') throw new SnapshotError('snapshot.json is missing source');
  if (typeof o.floor_usd !== 'number' || !Number.isSafeInteger(o.floor_usd) || o.floor_usd <= 0) {
    throw new SnapshotError('snapshot.json is missing a positive integer floor_usd');
  }
  if (!Array.isArray(o.protocols)) throw new SnapshotError('snapshot.json is missing protocols array');
  if (!Array.isArray(o.watchlist) || o.watchlist.some((s) => typeof s !== 'string')) {
    throw new SnapshotError('snapshot.json is missing watchlist array of slugs');
  }

  const protocols: SnapshotProtocol[] = o.protocols.map((v, i) => {
    if (typeof v !== 'object' || v === null || Array.isArray(v)) {
      throw new SnapshotError(`protocol ${i} is not an object`);
    }
    const p = v as Record<string, unknown>;
    if (typeof p.slug !== 'string' || typeof p.name !== 'string' || typeof p.tvl_usd !== 'number' || !Number.isFinite(p.tvl_usd)) {
      throw new SnapshotError(`protocol ${i} is missing slug, name, or finite tvl_usd`);
    }
    return {
      slug: p.slug,
      name: p.name,
      category: typeof p.category === 'string' ? p.category : null,
      chains: Array.isArray(p.chains) ? p.chains.filter((c): c is string => typeof c === 'string') : [],
      tvl_usd: p.tvl_usd,
      change_7d: typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : null,
      mcap_usd: typeof p.mcap_usd === 'number' && Number.isFinite(p.mcap_usd) ? p.mcap_usd : null,
      listed_at: typeof p.listed_at === 'string' ? p.listed_at : null,
      gecko_id: typeof p.gecko_id === 'string' ? p.gecko_id : null,
      symbol: typeof p.symbol === 'string' ? p.symbol : null,
    };
  });

  return {
    as_of: o.as_of,
    source: o.source,
    floor_usd: o.floor_usd,
    protocols,
    watchlist: o.watchlist as string[],
  };
}

/**
 * Gate self-check, run before any output is written: board size, slug integrity, rank
 * sequence, non-increasing implied value, farm-step shape, full watchlist coverage, and
 * the two penny-exact farm-cost identities (H6). Returns a problem string or null.
 */
export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  if (board.length < 100 || board.length > 4000) {
    return `board has ${board.length} rows (gate requires 100..4000)`;
  }
  const snapSlugs = new Set(snapshot.protocols.map((p) => p.slug));
  const seen = new Set<string>();
  for (const [i, r] of board.entries()) {
    if (!snapSlugs.has(r.slug)) return `unknown protocol slug ${r.slug}`;
    if (seen.has(r.slug)) return `duplicate slug ${r.slug}`;
    seen.add(r.slug);
    if (!r.name.trim()) return `empty name for ${r.slug}`;
    if (r.rank !== i + 1) return `row ${i} has rank ${r.rank}, expected ${i + 1}`;
    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0 || r.implied_value_usd > 100_000_000_000_000) {
      return `invalid implied_value_usd for ${r.slug}: ${r.implied_value_usd}`;
    }
    if (i > 0 && r.implied_value_usd > board[i - 1]!.implied_value_usd) {
      return `row ${i + 1} (${r.slug}) outranks row ${i} on implied_value_usd`;
    }
    if (r.farm_steps.length < 3 || r.farm_steps.length > 12) {
      return `${r.slug} has ${r.farm_steps.length} farm steps (must be 3..12)`;
    }
    for (const step of r.farm_steps) {
      const len = step.trim().length;
      if (len < 20 || len > 600) return `${r.slug} farm step length ${len} outside 20..600`;
    }
    const fe = r.farm_economics;
    const gasParts = toCents(fe.funding_gas_usd + fe.setup_gas_usd + fe.secondary_gas_usd + fe.cadence_gas_usd + fe.exit_gas_usd);
    if (Math.abs(gasParts - fe.gas_cost_usd) > 0.001) {
      return `${r.slug} gas components sum to ${gasParts}, expected ${fe.gas_cost_usd}`;
    }
    const totalParts = toCents(fe.gas_cost_usd + fe.opp_cost_usd);
    if (Math.abs(totalParts - fe.total_cost_usd) > 0.001) {
      return `${r.slug} total cost mismatch: ${totalParts} vs ${fe.total_cost_usd}`;
    }
  }
  const missing = snapshot.watchlist.filter((s) => !seen.has(s));
  if (missing.length > 0) return `missing ${missing.length} watchlist slugs: ${missing.slice(0, 5).join(', ')}`;
  if (board.length >= 2 && board[0]!.implied_value_usd === board[board.length - 1]!.implied_value_usd) {
    return 'all rows share the same implied_value_usd';
  }
  return null;
}

/**
 * Serialise the dashboard payload as the data script the page loads.
 * Emitting a plain script assignment — rather than a JSON file the
 * page would have to fetch — is what lets the dashboard work from a
 * bare file:// open with zero network requests.
 */
export function dataScript(radar: RadarData): string {
  return `window.RADAR=${JSON.stringify(radar)};\n`;
}
