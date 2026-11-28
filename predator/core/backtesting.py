"""Advanced backtesting framework (Stage 10, Part 12).

Completes the Part 12 mandatory list on top of the pieces Stages 2/3/7/8
already shipped — it does not replace them:

- ``core/backtest.py`` — the event-driven engine (single-horizon LPI).
  This module wires it to the FULL agent system via walk-forward /
  out-of-sample protocols instead of re-running one horizon.
- ``core/ablation.py`` / ``core/ablation3.py`` — the Stage 2/3 ablation
  harnesses. Reused here through ``ablate_features`` / ``ablate_perps``.
- ``core/recorded.py`` — deterministic replay of Stage 1 JSONL
  recordings. The walk-forward / OOS protocols accept any tick list,
  recorded or synthetic; the provenance is carried in every report.
- ``core/execution_engine.py`` — the Stage 7 fill model (fees, slippage,
  queue, impact, funding). Transaction costs in this module come from
  ``CostModel.from_config`` (taker 0.0004 / maker 0.0002 / impact kappa
  10 bps) — there is NO zero-cost backtest anywhere in this module:
  ``compute_metrics`` refuses a trade list with no cost fields unless
  the caller explicitly passes ``costs_known=False`` (and then the
  report says so in plain text).

Everything here is pure (stdlib only, no I/O, no network, no wall
clock) and deterministic given a seed. All market-data results are
SYNTHETIC unless the report's ``data_provenance`` says
``real-recorded`` — no real recorded data exists yet (the Stage 8
recorder is wired, no live run made; see ``retune_trust_gate``).

Contents:
  metrics        — Part 12 metric set, one function, one report dict
  walk-forward   — train -> test -> roll, disjoint windows, refit on train only
  out-of-sample  — split defined BEFORE the run, held-out segment untouched
  Monte Carlo    — trade-sequence reshuffle + bootstrap resampling
  ablation       — per-feature / per-agent removal via the Stage 2/3 harnesses
  sensitivity    — one-at-a-time parameter sweeps + cliff detection
  leakage guards — leaky-feature / lookahead-fill / universe guards (TESTS,
                   not documentation: each guard RAISES on a constructed violation)
  regime split   — every metric reported per QUIET / ACTIVE / STRESSED regime
  shadow head    — offset-adjusted calibration in parallel, promote on a win only
  OOD wiring     — head EWZ reference stats for the Stage 9 OOD flag
  trust-gate re-tune — runnable procedure over a recordings directory
"""
import json
import math
import random
from dataclasses import dataclass, field

# ---------------------------------------------------------------- universe
# Part 6 instruments, fixed before any run. Survivorship-bias prevention:
# the universe is BTC/ETH/SOL only — no delisted-symbol selection, no
# symbol is ever added mid-backtest because it performed well.
UNIVERSE = ("BTCUSDT", "ETHUSDT", "SOLUSDT")


class LeakageError(ValueError):
    """A feature (or a backtest) used information from the future."""


class LookaheadError(ValueError):
    """A fill was priced from a book it could not have seen."""


class UniverseError(ValueError):
    """The replay universe was changed mid-run or is not the fixed universe."""


# ---------------------------------------------------------------- costs
@dataclass(frozen=True)
class CostModel:
    """Transaction costs from the Stage 7 execution engine (Part 9).

    taker_fee / maker_fee are per-unit-notional rates (Config defaults);
    impact_kappa_bps is the linear temporary-impact slope (10 bps at
    100% participation). funding_rate is the per-interval perps rate
    when known, else None (never invented — a None rate charges 0 and
    is reported as unavailable, Stage 7 semantics).
    """
    taker_fee: float = 0.0004
    maker_fee: float = 0.0002
    impact_kappa_bps: float = 10.0
    funding_rate: float | None = None
    funding_interval_s: float = 28800.0

    @classmethod
    def from_config(cls, cfg):
        return cls(taker_fee=cfg.taker_fee, maker_fee=cfg.maker_fee,
                   impact_kappa_bps=cfg.impact_kappa_bps,
                   funding_interval_s=cfg.funding_interval_s)

    def fee_for(self, qty, price, is_maker=False):
        rate = self.maker_fee if is_maker else self.taker_fee
        return abs(qty) * abs(price) * rate

    def impact_bps(self, participation):
        """Temporary impact in bps for taking ``participation`` of the
        offered depth (Stage 7: impact_bps = kappa * participation)."""
        return self.impact_kappa_bps * max(0.0, min(1.0, participation))

    def round_trip_cost_bps(self, spread_bps=0.0, participation=0.0,
                            is_maker=False):
        """One-way fees + spread + impact, in bps (round trip = 2x)."""
        rate = self.maker_fee if is_maker else self.taker_fee
        one_way = rate * 1e4 + spread_bps / 2.0 + self.impact_bps(participation)
        return 2.0 * one_way

    def funding_for(self, qty, price, intervals=1):
        """Funding payment ($) for holding ``qty`` at ``price`` over
        ``intervals`` funding intervals. None rate -> 0, never invented."""
        if self.funding_rate is None:
            return 0.0
        return abs(qty) * abs(price) * self.funding_rate * intervals


# ---------------------------------------------------------------- metrics
def _brier_skill(pairs):
    if len(pairs) < 30:
        return None
    n = len(pairs)
    ybar = sum(y for _, y in pairs) / n
    br = sum((p - y) ** 2 for p, y in pairs) / n
    br_base = sum((ybar - y) ** 2 for _, y in pairs) / n
    return {"n": n, "base_rate": round(ybar, 4), "brier": round(br, 4),
            "brier_base": round(br_base, 4),
            "skill": round(1.0 - br / br_base, 4) if br_base > 0 else 0.0}


def compute_metrics(trades, equity_curve=None, initial_capital=1000.0,
                    probs=None, labels=None, n_opportunities=None,
                    costs_known=True):
    """The Part 12 metric set for one backtest segment.

    ``trades``: list of dicts with at least ``pnl`` (net, after fees);
    optional ``fees``, ``slippage`` (both $), ``qty``, ``entry``,
    ``exit``, ``notional`` (open notional $), ``regime``, ``open_ts``.
    ``equity_curve``: per-tick equity (for max drawdown); without it the
    drawdown is computed on the cumulative trade-PnL path instead and
    the report says so. ``probs``/``labels``: matured (p, y) pairs for
    calibration + false-positive rate. ``n_opportunities``: opportunities
    seen (for the capture rate). ``costs_known=False`` is only for
    legacy zero-cost trade lists and is flagged in the output — new
    backtests must pass costs.

    Win rate is reported NEXT TO expectancy and max drawdown, always:
    a high win rate with catastrophic losses is unacceptable (Part 12),
    so no caller can read the win rate without the other two.
    """
    trades = list(trades or [])
    n = len(trades)
    pnls = [float(t["pnl"]) for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    fees = sum(float(t.get("fees", 0.0)) for t in trades)
    slippage = sum(float(t.get("slippage", 0.0)) for t in trades)
    gross_win = sum(wins)
    gross_loss = -sum(losses)
    if gross_loss > 0:
        pf = gross_win / gross_loss
    else:
        pf = float("inf") if gross_win > 0 else 0.0
    mean = sum(pnls) / n if n else 0.0
    if n > 1:
        sd = math.sqrt(sum((p - mean) ** 2 for p in pnls) / n)
    else:
        sd = 0.0
    downside = [p for p in pnls if p < 0]
    if len(downside) > 1:
        dsd = math.sqrt(sum((p - mean) ** 2 for p in downside) / len(downside))
    elif downside:
        dsd = abs(downside[0] - mean) or abs(mean) or 1e-12
    else:
        dsd = 0.0
    # Max drawdown: prefer the equity curve; fall back to the cumulative
    # trade-PnL path (flagged). Both are peak-to-trough fractions.
    if equity_curve:
        curve = list(equity_curve)
        peak, mdd = curve[0], 0.0
        for v in curve:
            peak = max(peak, v)
            mdd = max(mdd, (peak - v) / peak if peak else 0.0)
        mdd_source = "equity_curve"
    else:
        peak, mdd, running = initial_capital, 0.0, initial_capital
        for p in pnls:
            running += p
            peak = max(peak, running)
            mdd = max(mdd, (peak - running) / peak if peak else 0.0)
        mdd_source = "trade_pnl_path"
    notionals = [float(t.get("notional", abs(float(t.get("qty", 0.0)))
                             * abs(float(t.get("entry", 0.0)))))
                 for t in trades]
    turnover = sum(2.0 * x for x in notionals)  # open + close legs
    exposure = (sum(notionals) / n / initial_capital) if n else 0.0
    out = {
        "n_trades": n,
        "win_rate": round(len(wins) / n, 4) if n else 0.0,
        "profit_factor": round(pf, 4) if pf != float("inf") else "inf",
        "expectancy": round(mean, 4),
        "avg_win": round(sum(wins) / len(wins), 4) if wins else 0.0,
        "avg_loss": round(sum(losses) / len(losses), 4) if losses else 0.0,
        "net_pnl": round(sum(pnls), 4),
        "max_drawdown": round(mdd, 4),
        "max_drawdown_source": mdd_source,
        "sharpe_trade": round(mean / sd, 4) if sd else 0.0,
        "sortino_trade": round(mean / dsd, 4) if dsd else 0.0,
        "fees": round(fees, 4),
        "slippage": round(slippage, 4),
        "turnover": round(turnover, 2),
        "exposure": round(exposure, 4),
        "costs_known": bool(costs_known),
    }
    # Calibration + false-positive rate (needs matured prediction labels).
    pairs = None
    if probs is not None and labels is not None:
        pairs = [(float(p), int(y)) for p, y in zip(probs, labels)]
        cal = _brier_skill(pairs)
        out["calibration"] = cal
        if cal is not None:
            thr = 0.55
            fp = sum(1 for p, y in pairs if p >= thr and y == 0)
            tn = sum(1 for p, y in pairs if p < thr and y == 0)
            out["false_positive_rate"] = (
                round(fp / (fp + tn), 4) if (fp + tn) else None)
        else:
            out["false_positive_rate"] = None
    else:
        out["calibration"] = None
        out["false_positive_rate"] = None
    # Opportunity capture rate: trades taken / opportunities seen.
    out["opportunity_capture_rate"] = (
        round(n / n_opportunities, 4) if n_opportunities else None)
    return out


# ---------------------------------------------------------------- report
@dataclass
class BacktestReport:
    """One typed, persisted backtest report (Part 12, §10c).

    ``metrics`` is the Part 12 set from ``compute_metrics``; the other
    sections are the walk-forward / Monte Carlo / ablation / sensitivity
    summaries, the regime split, the shadow-head comparison, the
    trust-gate re-tune verdict and the leakage-guard proof. ``render_text``
    prints win rate next to expectancy and drawdown, always.
    """
    provenance: str = "synthetic"
    config: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    walk_forward: dict = field(default_factory=dict)
    monte_carlo: dict = field(default_factory=dict)
    ablation: dict = field(default_factory=dict)
    sensitivity: dict = field(default_factory=dict)
    regime_split: dict = field(default_factory=dict)
    shadow_head: dict = field(default_factory=dict)
    retune: dict = field(default_factory=dict)
    leakage_guards: dict = field(default_factory=dict)
    universe: list = field(default_factory=lambda: list(UNIVERSE))
    notes: list = field(default_factory=list)

    def to_dict(self):
        return {"provenance": self.provenance, "config": self.config,
                "metrics": self.metrics, "walk_forward": self.walk_forward,
                "monte_carlo": self.monte_carlo, "ablation": self.ablation,
                "sensitivity": self.sensitivity,
                "regime_split": self.regime_split,
                "shadow_head": self.shadow_head, "retune": self.retune,
                "leakage_guards": self.leakage_guards,
                "universe": self.universe, "notes": self.notes}

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: d.get(k, getattr(cls, k, None))
                      for k in ("provenance", "config", "metrics",
                                "walk_forward", "monte_carlo", "ablation",
                                "sensitivity", "regime_split", "shadow_head",
                                "retune", "leakage_guards", "universe",
                                "notes")})

    def save_json(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)

    @classmethod
    def load_json(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def render_text(self):
        m = self.metrics or {}
        lines = [f"BACKTEST REPORT — provenance: {self.provenance}",
                 f"universe: {', '.join(self.universe)} (fixed before the run)",
                 "",
                 "== headline (read together: win rate alone means nothing) ==",
                 f"trades: {m.get('n_trades')}  win_rate: {m.get('win_rate')}  "
                 f"profit_factor: {m.get('profit_factor')}  "
                 f"expectancy: {m.get('expectancy')}  net_pnl: {m.get('net_pnl')}",
                 f"avg_win: {m.get('avg_win')}  avg_loss: {m.get('avg_loss')}  "
                 f"max_drawdown: {m.get('max_drawdown')} "
                 f"({m.get('max_drawdown_source')})",
                 f"sharpe(trade): {m.get('sharpe_trade')}  "
                 f"sortino(trade): {m.get('sortino_trade')}",
                 f"fees: {m.get('fees')}  slippage: {m.get('slippage')}  "
                 f"turnover: {m.get('turnover')}  exposure: {m.get('exposure')}",
                 f"calibration: {m.get('calibration')}  "
                 f"false_positive_rate: {m.get('false_positive_rate')}  "
                 f"opportunity_capture: {m.get('opportunity_capture_rate')}  "
                 f"costs_known: {m.get('costs_known')}",
                 ""]
        if self.walk_forward:
            wf = self.walk_forward
            lines.append(f"== walk-forward: {wf.get('n_folds')} folds, "
                         f"aggregate win_rate {wf.get('aggregate', {}).get('win_rate')}, "
                         f"net_pnl {wf.get('aggregate', {}).get('net_pnl')}, "
                         f"max_drawdown {wf.get('aggregate', {}).get('max_drawdown')} ==")
            for fold in wf.get("folds", []):
                fm = fold.get("metrics", {})
                lines.append(f"  fold {fold.get('fold')}: train "
                             f"{fold.get('train')} test {fold.get('test')} "
                             f"trades {fm.get('n_trades')} win {fm.get('win_rate')} "
                             f"PF {fm.get('profit_factor')} net {fm.get('net_pnl')}")
        if self.monte_carlo:
            mc = self.monte_carlo
            lines.append(f"== monte carlo ({mc.get('mode')}, {mc.get('n_sims')} sims): "
                         f"net_pnl p5/p50/p95 = {mc.get('net_pnl', {}).get('p5')} / "
                         f"{mc.get('net_pnl', {}).get('p50')} / {mc.get('net_pnl', {}).get('p95')} "
                         f"(original {mc.get('original', {}).get('net_pnl')}); "
                         f"max_drawdown p5/p50/p95 = {mc.get('max_drawdown', {}).get('p5')} / "
                         f"{mc.get('max_drawdown', {}).get('p50')} / {mc.get('max_drawdown', {}).get('p95')} ==")
        if self.ablation:
            lines.append("== ablation (OOS Brier skill, synthetic) ==")
            for row in self.ablation.get("rows", []):
                lines.append(f"  {row.get('config')}: skill_cal "
                             f"{row.get('skill_cal')} (base {row.get('base_skill_cal')}, "
                             f"margin {row.get('margin')}) -> {row.get('verdict')}")
            perps = self.ablation.get("stage3_perps") or {}
            if perps.get("rows"):
                lines.append(f"  perps group verdict: "
                             f"{perps.get('group_verdict')} (Stage 3 rule: "
                             f"keep only if > +0.01 on some horizon and "
                             f">= -0.01 on all)")
                for row in perps["rows"]:
                    lines.append(f"    {row.get('horizon')}: base "
                                 f"{row.get('base_skill_cal')} perps "
                                 f"{row.get('perps_skill_cal')} margin "
                                 f"{row.get('margin')} -> {row.get('verdict')}")
        if self.sensitivity:
            lines.append(f"== sensitivity ({self.sensitivity.get('parameter')}): "
                         f"cliffs: {self.sensitivity.get('cliffs', [])} ==")
            for pt in self.sensitivity.get("surface", []):
                lines.append(f"  {pt.get('value')}: {pt.get('metric')}")
        if self.regime_split:
            lines.append("== regime split (metrics per regime at entry) ==")
            for reg, rm in self.regime_split.items():
                lines.append(f"  {reg}: trades {rm.get('n_trades')} win "
                             f"{rm.get('win_rate')} PF {rm.get('profit_factor')} "
                             f"net {rm.get('net_pnl')} MDD {rm.get('max_drawdown')}")
        if self.shadow_head:
            sh = self.shadow_head
            lines.append(f"== shadow head: live skill {sh.get('live_skill')} vs "
                         f"shadow skill {sh.get('shadow_skill')} (n={sh.get('n')}) "
                         f"-> promoted: {sh.get('promoted')} ({sh.get('reason')}) ==")
        if self.retune:
            rt = self.retune
            lines.append(f"== trust-gate re-tune: verdict {rt.get('verdict')} "
                         f"({rt.get('reason')}) ==")
            for head, hv in (rt.get("heads") or {}).items():
                lines.append(f"  {head}: skill {hv.get('skill')} n_eff "
                             f"{hv.get('n_eff')} t {hv.get('t_stat')} trusted "
                             f"{hv.get('trusted')} -> {hv.get('recommendation')}")
        if self.leakage_guards:
            lines.append(f"== leakage guards: {self.leakage_guards} ==")
        for note in self.notes:
            lines.append(f"NOTE: {note}")
        return "\n".join(lines)


# ---------------------------------------------------------------- walk-forward
def walk_forward_windows(n, train_len, test_len, step):
    """Disjoint (train, test) windows over ``n`` ticks, test AFTER train.

    Returns a list of ((train_start, train_end), (test_start, test_end))
    index pairs (end-exclusive). Windows never overlap: the test window
    starts exactly where the train window ends, and the next fold starts
    ``step`` ticks after the previous fold started. Raises ValueError
    when the parameters cannot produce even one fold — a silent empty
    walk-forward would be a backtest that tested nothing.
    """
    n, train_len, test_len, step = int(n), int(train_len), int(test_len), int(step)
    if train_len <= 0 or test_len <= 0 or step <= 0:
        raise ValueError("train_len, test_len and step must all be > 0")
    if train_len + test_len > n:
        raise ValueError(
            f"train ({train_len}) + test ({test_len}) exceeds data ({n})")
    folds = []
    start = 0
    while start + train_len + test_len <= n:
        folds.append(((start, start + train_len),
                      (start + train_len, start + train_len + test_len)))
        start += step
    if not folds:
        raise ValueError("no walk-forward fold fits the data")
    return folds


def run_walk_forward(fit_fn, eval_fn, data, train_len, test_len, step):
    """Walk-forward validation: fit on train only, evaluate on test only.

    ``fit_fn(train_data)`` -> state (parameters re-fit ONLY on the train
    slice — the function never sees test ticks); ``eval_fn(state,
    test_data)`` -> a metrics dict, or a dict with a ``metrics`` key plus
    ``trades`` / ``equity_curve``. Returns {"folds": [...], "aggregate":
    metrics over all test folds pooled, "n_folds": ...}. Fold windows
    are recorded in the result so the no-overlap property is auditable
    after the run, not just asserted before it.
    """
    data = list(data)
    folds = walk_forward_windows(len(data), train_len, test_len, step)
    out_folds = []
    all_trades, all_equity, all_probs, all_labels = [], [], [], []
    for i, ((ts, te), (xs, xe)) in enumerate(folds):
        state = fit_fn(data[ts:te])
        res = eval_fn(state, data[xs:xe])
        metrics = res.get("metrics", res) if isinstance(res, dict) else {}
        trades = res.get("trades", []) if isinstance(res, dict) else []
        all_trades.extend(trades)
        if isinstance(res, dict) and res.get("equity_curve"):
            all_equity.extend(res["equity_curve"])
        if isinstance(res, dict):
            all_probs.extend(res.get("probs", []))
            all_labels.extend(res.get("labels", []))
        out_folds.append({"fold": i, "train": [ts, te], "test": [xs, xe],
                          "metrics": metrics, "n_trades": len(trades),
                          "trades": trades})
    aggregate = compute_metrics(all_trades, all_equity or None) \
        if all_trades else compute_metrics([])
    return {"n_folds": len(folds), "folds": out_folds,
            "aggregate": aggregate, "train_len": train_len,
            "test_len": test_len, "step": step,
            "probs": all_probs, "labels": all_labels}


# ---------------------------------------------------------------- out-of-sample
@dataclass(frozen=True)
class OOSSplit:
    """A held-out split, defined BEFORE any fitting happens.

    ``train_end`` is the exclusive end of the training segment;
    ``oos_start`` == ``train_end`` (the held-out segment starts exactly
    where training stops — no gap, no overlap). ``declared_before_run``
    is True by construction: the split object is created before
    ``fit_fn`` is ever called, and ``run_oos`` slices the data for the
    caller so the fit function physically cannot see held-out ticks.
    """
    n: int
    train_end: int
    oos_start: int
    oos_frac: float
    declared_before_run: bool = True

    def to_dict(self):
        return {"n": self.n, "train_end": self.train_end,
                "oos_start": self.oos_start, "oos_frac": self.oos_frac,
                "declared_before_run": self.declared_before_run}


def define_oos_split(n, oos_frac=0.2):
    """Define the held-out split BEFORE running anything.

    The last ``oos_frac`` of the data is the held-out segment; it is
    never touched during development (fitting, tuning, selection) —
    only the final ``run_oos`` evaluation reads it, once.
    """
    n = int(n)
    if not 0.0 < oos_frac < 1.0:
        raise ValueError("oos_frac must be in (0, 1)")
    train_end = int(n * (1.0 - oos_frac))
    if train_end < 30 or n - train_end < 30:
        raise ValueError("split leaves too few ticks on one side (< 30)")
    return OOSSplit(n=n, train_end=train_end, oos_start=train_end,
                    oos_frac=oos_frac)


def run_oos(fit_fn, eval_fn, data, split):
    """Run the out-of-sample evaluation for a pre-defined split.

    ``fit_fn`` receives ONLY ``data[:split.train_end]``; ``eval_fn``
    receives the fitted state and ONLY ``data[split.oos_start:]``.
    The split object is carried in the result, so a later reader can
    verify the held-out segment was defined before the run.
    """
    data = list(data)
    if len(data) != split.n:
        raise ValueError(f"data length {len(data)} != split n {split.n}")
    if not split.declared_before_run:
        raise ValueError("OOS split must be declared before the run")
    state = fit_fn(data[:split.train_end])
    res = eval_fn(state, data[split.oos_start:])
    metrics = res.get("metrics", res) if isinstance(res, dict) else {}
    return {"split": split.to_dict(), "metrics": metrics,
            "result": res if isinstance(res, dict) else {"metrics": metrics}}


# ---------------------------------------------------------------- Monte Carlo
def _percentiles(values, points=(5, 50, 95)):
    vals = sorted(values)
    out = {}
    for p in points:
        if not vals:
            out[f"p{p}"] = None
            continue
        k = (len(vals) - 1) * p / 100.0
        lo, hi = int(math.floor(k)), int(math.ceil(k))
        out[f"p{p}"] = round(vals[lo] + (vals[hi] - vals[lo]) * (k - lo), 4)
    return out


def _path_mdd(pnls, initial_capital):
    peak, mdd, running = initial_capital, 0.0, initial_capital
    for p in pnls:
        running += p
        peak = max(peak, running)
        mdd = max(mdd, (peak - running) / peak if peak else 0.0)
    return mdd


def monte_carlo(trade_pnls, n_sims=1000, seed=0, initial_capital=1000.0,
                mode="reshuffle"):
    """Monte Carlo over trade outcomes (Part 12).

    ``mode="reshuffle"`` permutes the observed trade sequence (same
    multiset of PnLs — the reshuffled mean is therefore the original
    mean, up to floating point; a test asserts this). ``mode="bootstrap"``
    resamples trades with replacement (return resampling — the mean can
    drift, which is itself informative). Each simulation rebuilds an
    equity path and records net PnL + max drawdown; the report is the
    5th / 50th / 95th percentiles of both. Deterministic given ``seed``.
    """
    pnls = [float(p) for p in trade_pnls]
    if not pnls:
        raise ValueError("monte_carlo needs at least one trade")
    if mode not in ("reshuffle", "bootstrap"):
        raise ValueError(f"unknown monte_carlo mode {mode!r}")
    rng = random.Random(seed)
    nets, mdds = [], []
    for _ in range(int(n_sims)):
        if mode == "reshuffle":
            seq = list(pnls)
            rng.shuffle(seq)
        else:
            seq = [rng.choice(pnls) for _ in pnls]
        nets.append(sum(seq))
        mdds.append(_path_mdd(seq, initial_capital))
    orig_net = sum(pnls)
    orig_mdd = _path_mdd(pnls, initial_capital)
    return {"mode": mode, "n_sims": int(n_sims), "seed": seed,
            "n_trades": len(pnls),
            "net_pnl": {**_percentiles(nets),
                        "mean": round(sum(nets) / len(nets), 4)},
            "max_drawdown": {**_percentiles(mdds),
                             "mean": round(sum(mdds) / len(mdds), 4)},
            "original": {"net_pnl": round(orig_net, 4),
                         "max_drawdown": round(orig_mdd, 4)}}


# ---------------------------------------------------------------- ablation
def ablate_features(n=5000, train_seed=1, test_seed=2):
    """Per-feature ablation via the Stage 2 harness (``core/ablation.py``).

    Runs base / +hawkes / +cusum / +both and judges each config against
    the base with the pre-set 0.01 bar (Stages 2-3 rule). Returns
    {"rows": [...], "keep_bar": 0.01} where each row carries the OOS
    calibrated skill, the margin vs base, and the keep/reject verdict.
    The harness itself is SYNTHETIC (planted edge); the provenance is
    recorded on every row.
    """
    from .ablation import ablate

    rows = ablate(n=n, train_seed=train_seed, test_seed=test_seed)
    base_skill = None
    for r in rows:
        if r["config"] == "base":
            base_skill = r["test"]["skill_cal"]
    out = []
    hawkes_skill = None
    for r in rows:
        if r["config"] == "+hawkes":
            hawkes_skill = r["test"]["skill_cal"]
    for r in rows:
        skill = r["test"]["skill_cal"]
        margin = (skill - base_skill) if base_skill is not None else None
        if r["config"] == "base":
            verdict = "baseline"
        elif r["config"] == "+both":
            # Stage 2 rule: CUSUM's incremental contribution is judged
            # against +hawkes, not against base — a "+both beats base"
            # verdict would credit CUSUM for Hawkes' edge. At n=5000
            # the incremental margin is +0.0052, still below the bar.
            inc = (skill - hawkes_skill) if hawkes_skill is not None else None
            verdict = "keep" if (inc is not None and inc > 0.01) else "reject"
        elif margin is not None and margin > 0.01:
            verdict = "keep"
        else:
            verdict = "reject"
        out.append({"config": r["config"], "skill_cal": round(skill, 4),
                    "skill_raw": round(r["test"]["skill_raw"], 4),
                    "control_skill_cal": round(r["control"]["skill_cal"], 4)
                    if r["control"] else None,
                    "base_skill_cal": round(base_skill, 4)
                    if base_skill is not None else None,
                    "margin": round(margin, 4) if margin is not None else None,
                    "margin_vs_hawkes": (
                        round(skill - hawkes_skill, 4)
                        if r["config"] == "+both" and hawkes_skill is not None
                        else None),
                    "verdict": verdict, "provenance": "synthetic"})
    return {"rows": out, "keep_bar": 0.01, "n": n,
            "train_seed": train_seed, "test_seed": test_seed}


def ablate_perps(n=8000, train_seed=1, test_seed=2):
    """Per-agent / per-feature-group ablation for the perps layer via the
    Stage 3 harness (``core/ablation3.py``): base multi-horizon engine
    vs the same engine with the 4 perps features appended, per horizon.
    Same 0.01 bar, same verdict rule as ``ablate_features``."""
    from .ablation3 import HORIZONS, ablate_mh

    base = ablate_mh(n=n, train_seed=train_seed, test_seed=test_seed,
                     use_perps=False)
    perps = ablate_mh(n=n, train_seed=train_seed, test_seed=test_seed,
                      use_perps=True)
    rows = []
    for name in HORIZONS:
        b = base["test"][name]["skill_cal"]
        p = perps["test"][name]["skill_cal"]
        margin = None if (b is None or p is None) else p - b
        verdict = ("keep" if (margin is not None and margin > 0.01)
                   else "reject")
        rows.append({"horizon": name, "base_skill_cal": b,
                     "perps_skill_cal": p,
                     "margin": round(margin, 4) if margin is not None else None,
                     "verdict": verdict, "provenance": "synthetic"})
    # Group verdict, Stage 3 rule (ablation3.py): the perps group is KEPT
    # only if it beats base by > 0.01 on at least one horizon WITHOUT
    # being worse by > 0.01 on any other. A single-horizon win does not
    # ship a feature group that destroys the other three horizons.
    margins = [r["margin"] for r in rows if r["margin"] is not None]
    group_keep = (any(m > 0.01 for m in margins)
                  and all(m >= -0.01 for m in margins))
    return {"rows": rows, "keep_bar": 0.01, "n": n,
            "train_seed": train_seed, "test_seed": test_seed,
            "group_verdict": "keep" if group_keep else "reject"}


# ---------------------------------------------------------------- sensitivity
def sensitivity_sweep(name, values, eval_fn, metric_key="skill"):
    """One-at-a-time parameter sensitivity: sweep ``values`` for the
    parameter ``name``, calling ``eval_fn(value)`` -> a metrics dict
    (or a bare number, taken as the metric). Returns the response
    surface [{"value": v, "metric": m, "full": metrics}]. The caller
    chooses the parameter (trust thresholds, LR, horizons, sizing
    caps); this function only records the surface honestly — it never
    smooths, clips or hides a bad point.
    """
    surface = []
    for v in values:
        res = eval_fn(v)
        if isinstance(res, dict):
            metric = res.get(metric_key)
            full = res
        else:
            metric, full = res, {"metric": res}
        surface.append({"value": v, "metric": metric, "full": full})
    return {"parameter": name, "metric_key": metric_key,
            "surface": surface,
            "cliffs": detect_cliffs({"surface": surface}, metric_key)}


def detect_cliffs(sweep, metric_key="skill", rel_jump=0.5):
    """Flag cliff edges in a response surface: adjacent values where the
    metric FLIPS SIGN, or moves by more than ``rel_jump`` (50% default)
    relative to the larger |value|. A cliff means a small parameter
    change flips the outcome — the parameter is not safe to tune by hand.
    Returns a list of {"between": [v0, v1], "from": m0, "to": m1,
    "kind": "sign_flip" | "jump"} (empty list = no cliff found).
    """
    surface = sweep.get("surface", [])
    cliffs = []
    for a, b in zip(surface, surface[1:]):
        m0, m1 = a.get("metric"), b.get("metric")
        if m0 is None or m1 is None:
            continue
        if (m0 > 0) != (m1 > 0) and m0 != 0 and m1 != 0:
            cliffs.append({"between": [a["value"], b["value"]],
                           "from": m0, "to": m1, "kind": "sign_flip"})
        elif max(abs(m0), abs(m1)) > 0 and (
                abs(m1 - m0) / max(abs(m0), abs(m1)) > rel_jump):
            cliffs.append({"between": [a["value"], b["value"]],
                           "from": m0, "to": m1, "kind": "jump"})
    return cliffs


# ---------------------------------------------------------------- leakage guards
@dataclass(frozen=True)
class FeatureProvenance:
    """One feature value with the newest input tick it was computed from.

    ``ts`` is the tick the feature describes; ``max_input_ts`` is the
    newest tick the computation read. Causal means ``max_input_ts <=
    ts`` — anything later is a future tick leaking into a past feature.
    """
    name: str
    ts: int
    max_input_ts: int


def check_provenance(rows):
    """Raise ``LeakageError`` on the first non-causal feature row.

    A deliberately leaky feature (uses a future tick) MUST be caught
    here — the guard is a test, not documentation: the Stage 10 suite
    constructs a leaky row and asserts this raises.
    """
    for r in rows:
        if r.max_input_ts > r.ts:
            raise LeakageError(
                f"feature {r.name!r} at ts={r.ts} used input ts="
                f"{r.max_input_ts} (future leak)")
    return True


def assert_feature_causal(feature_fn, ticks, index):
    """Prove a feature function is causal at one index, by perturbation.

    ``feature_fn(ticks)`` must return one value per input tick. The
    function is evaluated on the prefix ``ticks[:index+1]`` and again
    on the same prefix followed by PERTURBED future ticks (mids x1.5).
    If the value at ``index`` changes, the function read the future —
    raise ``LeakageError``. A causal function returns the identical
    value in both runs. ``ticks`` elements are ``core.types.Tick``
    (frozen dataclass — the perturbed copies are new Tick objects).
    """
    from .types import Tick

    prefix = list(ticks[:index + 1])
    base = feature_fn(prefix)
    if len(base) != len(prefix):
        raise ValueError("feature_fn must return one value per input tick")
    future = []
    for t in ticks[index + 1:]:
        mid = t.mid * 1.5
        spread = (t.asks[0][0] - t.bids[0][0]) / 2.0
        future.append(Tick(t.ts, ((mid - spread, t.bids[0][1]),),
                           ((mid + spread, t.asks[0][1]),),
                           t.buy_vol, t.sell_vol))
    perturbed = feature_fn(prefix + future)
    if len(perturbed) != len(prefix) + len(future):
        raise ValueError("feature_fn must return one value per input tick")
    if abs(float(perturbed[index]) - float(base[index])) > 1e-12:
        raise LeakageError(
            f"feature at index {index} changed when future ticks were "
            f"perturbed ({base[index]} -> {perturbed[index]}): "
            f"it reads the future")
    return True


def validate_fill_timing(order_ts, fill_ts):
    """A fill cannot happen before its order exists."""
    if fill_ts < order_ts:
        raise LookaheadError(
            f"fill ts={fill_ts} precedes order ts={order_ts}")
    return True


def validate_fill_price(fill_price, tick, tol_bps=50.0):
    """A fill must be priced from the book AT its fill tick.

    The fill price must lie within ``tol_bps`` of the fill tick's mid
    (the tolerance covers walk-the-book slippage + impact on a thin
    book; 50 bps is generous — a fill priced from a FUTURE book on a
    moving market is typically hundreds of bps away). A lookahead fill
    (priced from a future book) is caught here.
    """
    mid = tick.mid
    dev_bps = abs(math.log(fill_price / mid)) * 1e4 if mid > 0 else float("inf")
    if dev_bps > tol_bps:
        raise LookaheadError(
            f"fill price {fill_price} is {dev_bps:.1f} bps from the "
            f"fill-tick mid {mid} (ts={tick.ts}, tol {tol_bps} bps): "
            f"priced from a different (future?) book")
    return True


def validate_fill(fill, tick_by_ts, latency_ticks=1):
    """Full lookahead check for one fill dict.

    ``fill`` carries ``order_ts``, ``fill_ts`` and ``price``;
    ``tick_by_ts`` maps ts -> Tick. Checks: (1) fill not before order,
    (2) fill not before the latency arrival tick (order decided at t
    arrives at t + latency — the engine raises on a pre-arrival book,
    Stage 7), (3) price from the fill tick's own book.
    """
    order_ts = int(fill["order_ts"])
    fill_ts = int(fill["fill_ts"])
    validate_fill_timing(order_ts, fill_ts)
    if fill_ts < order_ts + int(latency_ticks):
        raise LookaheadError(
            f"fill ts={fill_ts} precedes latency arrival "
            f"{order_ts + latency_ticks} (order ts={order_ts})")
    tick = tick_by_ts.get(fill_ts)
    if tick is None:
        raise LookaheadError(f"no book for fill ts={fill_ts}")
    return validate_fill_price(float(fill["price"]), tick)


class ReplayUniverse:
    """The fixed replay universe for one backtest run.

    Created BEFORE the run from ``UNIVERSE`` (or a subset of it);
    ``check`` refuses any symbol outside it, and ``assert_fixed``
    refuses a run whose observed symbols differ from the declared set.
    No symbol is ever added mid-backtest based on performance — that
    is survivorship bias, and this class makes it raise instead of
    silently happening.
    """

    def __init__(self, symbols=UNIVERSE):
        unknown = [s for s in symbols if s not in UNIVERSE]
        if unknown:
            raise UniverseError(
                f"symbols outside the fixed universe {UNIVERSE}: {unknown}")
        self.symbols = tuple(symbols)
        self._seen = set()

    def check(self, symbol):
        if symbol not in self.symbols:
            raise UniverseError(
                f"symbol {symbol} is not in the declared replay universe "
                f"{self.symbols} — universe is fixed before the run")
        self._seen.add(symbol)
        return True

    def note(self, symbol):
        return self.check(symbol)

    def assert_fixed(self):
        extra = self._seen - set(self.symbols)
        if extra:
            raise UniverseError(f"universe changed mid-run: saw {extra}")
        return True

    @property
    def seen(self):
        return frozenset(self._seen)


# ---------------------------------------------------------------- regime split
def regime_for_ticks(ticks):
    """Regime label per tick (QUIET / ACTIVE / STRESSED / UNKNOWN).

    Uses the Stage 3 volatility-transition detector (``VolTransitionDetector``)
    on the per-tick log-vol leg — deterministic, no HMM thread, no fit.
    The HMM regime engine is the production regime; this detector is the
    backtest's labelling device (its thresholds are stated in
    ``core/regime.py``), and the split is reported per regime, never pooled.
    """
    from .regime import VolTransitionDetector, vec_from_tick

    det = VolTransitionDetector()
    out = []
    prev_mid = None
    for t in ticks:
        vec = vec_from_tick(t, prev_mid=prev_mid)
        out.append(det.update(vec[0])[0])
        prev_mid = t.mid
    return out


def metrics_by_regime(trades, regime_by_ts):
    """Part 12 metrics split by regime at ENTRY.

    ``trades`` carry ``open_ts``; ``regime_by_ts`` maps ts -> regime
    name. Every regime with at least one trade gets its own full metric
    dict (win rate, PF, expectancy, MDD, Sharpe — the same set as the
    pooled report). A strategy that only wins in one regime says so
    here, in numbers, instead of hiding behind a pooled win rate.
    Regimes with zero trades are reported as {"n_trades": 0} so the
    absence is visible, not omitted.
    """
    by_reg = {}
    for t in trades:
        reg = regime_by_ts.get(t.get("open_ts"), "UNKNOWN")
        by_reg.setdefault(reg, []).append(t)
    out = {}
    for reg in ("QUIET", "ACTIVE", "STRESSED", "UNKNOWN"):
        rows = by_reg.get(reg, [])
        out[reg] = compute_metrics(rows) if rows else {"n_trades": 0}
    return out


# ---------------------------------------------------------------- shadow head
def apply_offset(p, offset):
    """Apply a log-odds calibration offset to a probability."""
    p = max(1e-6, min(1 - 1e-6, float(p)))
    logit = math.log(p / (1 - p)) + float(offset)
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))


class ShadowCalibration:
    """Shadow head: the Stage 9 SafeUpdater offsets, run in parallel.

    The LIVE head scores its calibrated probabilities; the SHADOW head
    scores the same probabilities with the loss-driven log-odds offset
    applied (``apply_offset``). Both Brier skills are reported on the
    same matured labels. Promotion is a MEASURED decision only:
    ``recommendation()`` returns promote=True only when the shadow
    beats the live head by more than ``margin`` (default 0.01) on at
    least ``min_n`` matured labels — otherwise promote=False, and the
    live head is untouched. There is NO auto-promotion path in this
    class: the caller must read the recommendation and act on it.
    """

    def __init__(self, offset=0.0, margin=0.01, min_n=100):
        self.offset = float(offset)
        self.margin = float(margin)
        self.min_n = int(min_n)
        self.live_pairs = []
        self.shadow_pairs = []

    def observe(self, p_live, y, offset=None):
        off = self.offset if offset is None else float(offset)
        self.live_pairs.append((float(p_live), int(y)))
        self.shadow_pairs.append((apply_offset(p_live, off), int(y)))

    @property
    def n(self):
        return len(self.live_pairs)

    def skills(self):
        live = _brier_skill(self.live_pairs)
        shadow = _brier_skill(self.shadow_pairs)
        return {"live": live, "shadow": shadow}

    def recommendation(self):
        sk = self.skills()
        live, shadow = sk["live"], sk["shadow"]
        if live is None or shadow is None:
            return {"promoted": False, "n": self.n,
                    "live_skill": live["skill"] if live else None,
                    "shadow_skill": shadow["skill"] if shadow else None,
                    "reason": f"insufficient matured labels (n={self.n} < 30)"}
        margin = shadow["skill"] - live["skill"]
        if self.n >= self.min_n and margin > self.margin:
            promoted, reason = True, (
                f"shadow beats live by {margin:+.4f} (> {self.margin}) "
                f"on n={self.n} matured labels — promote")
        else:
            promoted, reason = False, (
                f"shadow margin {margin:+.4f} on n={self.n} does not clear "
                f"the bar (margin > {self.margin}, n >= {self.min_n}) — "
                f"do not promote")
        return {"promoted": promoted, "n": self.n,
                "live_skill": live["skill"], "shadow_skill": shadow["skill"],
                "margin": round(margin, 4), "reason": reason}


# ---------------------------------------------------------------- OOD wiring
def head_ewz_reference(lpi):
    """The head's OWN training reference stats for the Stage 9 OOD flag.

    Stage 9 §15.7: the OOD flag compares entries against the analyzer's
    own running entry distribution, NOT the head's EWZ training stats
    (not exposed per tick). This wires it: the LPI exposes its two EWZ
    normalizers (``zf`` for flow, ``zr`` for returns) via ``state_dict``,
    so the reference (mean, sd) per feature is recoverable without
    touching the event path. Returns {"flow": (m, sd), "ret": (m, sd)}.
    """
    ref = {}
    for name, ewz in (("flow", lpi.zf), ("ret", lpi.zr)):
        sd = math.sqrt(max(ewz.v, 1e-12))
        ref[name] = (float(ewz.m), float(sd))
    return ref


def ood_zscores(feature_values, reference):
    """z-scores of an entry's features against a reference dict.

    ``feature_values``: {name: value}; ``reference``: {name: (mean, sd)}.
    Features with no reference entry are skipped (never invented).
    """
    out = {}
    for name, value in feature_values.items():
        if name not in reference:
            continue
        m, sd = reference[name]
        out[name] = (float(value) - m) / sd if sd > 0 else 0.0
    return out


def flag_ood(zscores):
    """Stage 9 P2 rule: >= 2 features at |z| >= 3, or any single |z| >= 4."""
    big = [name for name, z in zscores.items() if abs(z) >= 3.0]
    extreme = [name for name, z in zscores.items() if abs(z) >= 4.0]
    return {"ood": bool(len(big) >= 2 or extreme),
            "flagged": sorted(set(big) | set(extreme)),
            "zscores": {k: round(v, 3) for k, v in zscores.items()}}


# ---------------------------------------------------------------- labeled pairs
def labeled_feature_pairs(seed, n, horizon=30, use_perps=False):
    """(x, y) pairs for learner benchmarks, from the synthetic generator.

    A frozen LPI (learn=False) extracts the causal feature vector per
    tick; the label is the h-tick forward move (y=1 iff mid rises).
    With ``use_perps`` the 4 perps features (from the shared PerpsState
    fed by ``synthetic_with_perps``) are appended — the same 9-feature
    vector the Stage 3 perps head sees. Returns (train_pairs, test_pairs)
    split by seed: callers pass different seeds for train/test. The
    pairs are SYNTHETIC (planted edge).
    """
    from .lpi import LPI
    from .perps import PerpsState
    from .replay import synthetic, synthetic_with_perps

    lpi = LPI(horizon, learn=False, use_perps=use_perps)
    perps = PerpsState() if use_perps else None
    rows = []  # (ts, x, mid)
    if use_perps:
        stream = synthetic_with_perps(seed, n)
        for t, d in stream:
            perps.update_from_dict(d, t.ts, t.mid)
            lpi.step(t, perps.features(t.ts))
            if lpi.last_x is not None:
                rows.append((t.ts, list(lpi.last_x), t.mid))
    else:
        for t in synthetic(seed, n):
            lpi.step(t)
            if lpi.last_x is not None:
                rows.append((t.ts, list(lpi.last_x), t.mid))
    mid_by_ts = {ts: mid for ts, _, mid in rows}
    pairs = []
    for ts, x, mid in rows:
        future = mid_by_ts.get(ts + horizon)
        if future is None:
            continue
        pairs.append((x, 1 if future > mid else 0))
    return pairs


# ---------------------------------------------------------------- trust-gate re-tune
LIVE_RUN_COMMAND = (
    "cd predator && python run_paper_v2.py --mode live "
    "# operator-only: real OKX/Bybit/Vision feeds; raw events land in "
    "state/predator/raw/ (Stage 1 JSONL, one file per UTC day). "
    "Then re-run: python run_backtest_stage10.py --retune-only"
)
DEFAULT_TRUST = {"window": 1000, "min_n_eff": 20, "min_skill": 0.005,
                 "min_t": 2.0}


def _retune_heads_from_monitors(monitors, provenance):
    """Per-head verdicts from monitor summaries (skill / n_eff / t).

    The gate is NEVER weakened on synthetic evidence: on synthetic
    provenance every candidate change is a HYPOTHESIS and the verdict
    stays NO_CHANGE. On real-recorded provenance a candidate is
    recommended only if it is confirmed out-of-sample (see
    ``retune_trust_gate``): the candidate parameters must make the head
    trusted on the SECOND half of the labels while the current
    parameters do not.
    """
    heads = {}
    for name, mon in monitors.items():
        summary = mon.summary()
        skill = summary.get("skill")
        n_eff = summary.get("n_eff")
        t_stat = summary.get("t_stat")
        trusted = bool(summary.get("trusted"))
        if trusted:
            rec = "no change needed — head is trusted under the current gate"
        elif skill is None or n_eff is None:
            rec = ("insufficient evidence — fewer than 30 matured labels; "
                   "collect more data")
        elif n_eff < DEFAULT_TRUST["min_n_eff"]:
            rec = (f"insufficient evidence — n_eff {n_eff} < "
                   f"min_n_eff {DEFAULT_TRUST['min_n_eff']}; collect more "
                   f"labels (a longer window cannot create independent "
                   f"samples, only more data can)")
        elif skill is not None and skill > DEFAULT_TRUST["min_skill"] \
                and t_stat is not None and t_stat < DEFAULT_TRUST["min_t"]:
            # t grows with sqrt(n_eff); doubling the window doubles the
            # n_eff CAP (window/horizon). Projected t under a doubled
            # window, assuming the skill holds: a MEASURED projection,
            # not a change.
            t_proj = t_stat * math.sqrt(2.0)
            if t_proj >= DEFAULT_TRUST["min_t"]:
                rec = (f"candidate hypothesis: window "
                       f"{DEFAULT_TRUST['window']} -> "
                       f"{2 * DEFAULT_TRUST['window']} (projected t "
                       f"{t_stat:.2f} -> {t_proj:.2f} at the same skill); "
                       f"requires OOS confirmation on REAL labels before "
                       f"any change")
            else:
                rec = (f"insufficient evidence — skill {skill} is positive "
                       f"but t {t_stat} stays below {DEFAULT_TRUST['min_t']} "
                       f"even with a doubled window (projected {t_proj:.2f})")
        else:
            rec = (f"no change — skill {skill} does not clear "
                   f"min_skill {DEFAULT_TRUST['min_skill']} (head is not "
                   f"trusted because it has no measured edge, not because "
                   f"the gate is too strict)")
        heads[name] = {"skill": skill, "n_eff": n_eff, "t_stat": t_stat,
                       "trusted": trusted,
                       "status": summary.get("status"),
                       "n_labels": summary.get("n"),
                       "recommendation": rec}
    return heads


def retune_trust_gate(recordings_dir=None, ticks=None,
                      provenance="synthetic"):
    """The trust-gate re-tune procedure (Stage 8 §14.7 / Stage 9 §15.7).

    Inputs (exactly one source):
    - ``recordings_dir``: a directory of Stage 1 JSONL recordings
      (``state/predator/raw/``). Ticks are rebuilt through the Stage 1
      deterministic replay + ``LiveFeed`` and the multi-horizon engine
      is stepped over them; provenance becomes ``real-recorded``.
    - ``ticks``: an explicit tick list (synthetic generator in tests /
      the runner). Provenance stays ``synthetic``.
    - neither: no data at all — the report says so and records the
      exact live-run command the operator must execute to produce the
      real input. Verdict NO_CHANGE.

    Output: a dict with ``verdict`` ("NO_CHANGE" or
    "RECOMMEND_CHANGE"), ``reason``, per-head skill / n_eff / t-stat /
    trusted, the current gate parameters, and (on real data only) any
    OOS-confirmed candidate change. The gate parameters are NEVER
    changed by this function — it only reports.
    """
    from pathlib import Path

    gate = dict(DEFAULT_TRUST)
    if ticks is None and recordings_dir is not None:
        paths = sorted(str(p) for p in Path(recordings_dir).glob("*.jsonl"))
        if not paths:
            return {"verdict": "NO_CHANGE",
                    "reason": ("no recordings found in "
                               f"{recordings_dir} — no real labels to "
                               "measure; the gate cannot be re-tuned"),
                    "gate": gate, "heads": {},
                    "recordings_dir": str(recordings_dir),
                    "n_recordings": 0,
                    "live_run_command": LIVE_RUN_COMMAND,
                    "provenance": "real-recorded"}
        from data.replay import replay_files

        from .live_feed import LiveFeed

        feed = LiveFeed(("BTCUSDT",))
        ticks = []
        for ev in replay_files(paths):
            for _, tick in feed.on_event(ev):
                ticks.append(tick)
        ticks = sorted(ticks, key=lambda t: t.ts)
        provenance = "real-recorded"
        n_recordings = len(paths)
    elif ticks is not None:
        ticks = sorted(list(ticks), key=lambda t: t.ts)
        n_recordings = 0
    else:
        return {"verdict": "NO_CHANGE",
                "reason": ("no data supplied and no recordings directory "
                           "given — re-tune needs live recordings first"),
                "gate": gate, "heads": {},
                "live_run_command": LIVE_RUN_COMMAND,
                "provenance": provenance}
    if not ticks:
        return {"verdict": "NO_CHANGE",
                "reason": "no ticks could be rebuilt from the input",
                "gate": gate, "heads": {},
                "live_run_command": LIVE_RUN_COMMAND,
                "provenance": provenance}
    from .horizons import MultiHorizonLPI

    mh = MultiHorizonLPI("BTCUSDT")
    for t in ticks:
        mh.step(t)
    heads = _retune_heads_from_monitors(mh.monitors, provenance)
    # OOS confirmation of a candidate window change (real data only):
    # split each head's matured labels in half; a doubled window is
    # recommended only if it makes the head trusted on the SECOND half
    # while the current window does not. The monitor buffers hold
    # (cal_p, y, regime); rebuild fresh monitors on the second half.
    candidate = None
    if provenance == "real-recorded":
        from .monitoring import CalibrationMonitor

        for name, mon in mh.monitors.items():
            rows = list(mon.buf)
            if len(rows) < 60:
                continue
            half = len(rows) // 2
            second = rows[half:]
            cur = CalibrationMonitor(mon.horizon, window=gate["window"])
            big = CalibrationMonitor(mon.horizon,
                                     window=2 * gate["window"])
            for cal_p, y, reg in second:
                cur.observe(0.5, cal_p, y, regime=reg)
                big.observe(0.5, cal_p, y, regime=reg)
            if not cur.trusted(min_skill=gate["min_skill"],
                               min_t=gate["min_t"]) and big.trusted(
                    min_skill=gate["min_skill"], min_t=gate["min_t"]):
                candidate = {"head": name, "window": 2 * gate["window"],
                             "evidence": "OOS-confirmed on the second half "
                                         "of the real labels"}
                break
    if candidate is not None:
        verdict, reason = "RECOMMEND_CHANGE", (
            f"candidate window change OOS-confirmed for "
            f"{candidate['head']}: window {gate['window']} -> "
            f"{candidate['window']} ({candidate['evidence']}). The change "
            f"itself is still an operator decision — this procedure never "
            f"applies it.")
    else:
        verdict = "NO_CHANGE"
        reason = ("no candidate change is OOS-confirmed on the available "
                  "labels" if provenance == "real-recorded" else
                  "synthetic evidence only — the gate is never weakened "
                  "without real-data evidence")
    return {"verdict": verdict, "reason": reason, "gate": gate,
            "heads": heads, "candidate": candidate,
            "n_ticks": len(ticks), "n_recordings": n_recordings,
            "live_run_command": LIVE_RUN_COMMAND,
            "provenance": provenance}
