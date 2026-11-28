def decide(p_up, cfg, tp_bps, sl_bps, cost_bps, thr=0.55):
    """BUY / SELL / WAIT using expected net edge in bps. p_up must be calibrated
    (stage 1 only uses raw online-logit output; calibration is TODO)."""
    for side, p in ((1, p_up), (-1, 1 - p_up)):
        edge = p * tp_bps - (1 - p) * sl_bps - cost_bps
        if p >= thr and edge >= cfg.min_edge_bps:
            return "BUY" if side > 0 else "SELL", edge
    return "WAIT", 0.0
