"""Shared REML / Hartung-Knapp meta-analysis machinery (anchor-validated).

All functions are verbatim copies of the frozen implementations used for every
pooled number in the manuscript:
  - meta_reml          : REML pooled estimate + Wald CI + conservative modified
                         Hartung-Knapp (HK) CI + prediction interval + I2.
  - fe_pool            : fixed-effect inverse-variance pool (S11b stage 1).
  - s11b_two_stage     : S11b overall pattern - within-cohort FE pool, then
                         cross-cohort REML + modified HK.
  - pool_16s_two_stage : 16S stratified pattern - within-origin REML, then
                         cross-origin REML + modified HK.
  - pool_joint         : joint 16S+shotgun pattern - 16S origin-nested stage-1
                         estimates pooled with individual shotgun cells via
                         plain REML (shotgun cells are independent cohorts).
  - meta_reg_qm        : REML meta-regression with omnibus Q_M over
                         non-intercept coefficients.

No random numbers are used anywhere in this module; every result is
deterministic given the frozen per-cell inputs.
"""
import numpy as np
from scipy import optimize, stats

SEED = 20261204  # project-wide frozen Monte Carlo seed (documented; unused here)


def meta_reml(y, se):
    """REML meta-analysis with conservative modified Hartung-Knapp interval."""
    y, se = np.asarray(y, float), np.asarray(se, float)
    good = np.isfinite(y) & np.isfinite(se) & (se > 0)
    y, v = y[good], se[good] ** 2
    k = len(y)
    if not k:
        return dict(K=0)
    if k == 1:
        return dict(K=1, beta=y[0], SE=np.sqrt(v[0]),
                    wald_low=y[0] - 1.96 * np.sqrt(v[0]),
                    wald_high=y[0] + 1.96 * np.sqrt(v[0]),
                    hk_low=np.nan, hk_high=np.nan, tau2=np.nan, I2=np.nan,
                    p=2 * stats.norm.sf(abs(y[0] / np.sqrt(v[0]))), hk_p=np.nan,
                    pi_low=np.nan, pi_high=np.nan)

    def obj(tau):
        w = 1 / (v + tau)
        mu = (w * y).sum() / w.sum()
        return .5 * (np.log(v + tau).sum() + np.log(w.sum())
                     + (w * (y - mu) ** 2).sum())

    upper = max(1., np.var(y) * 10)
    fit = optimize.minimize_scalar(obj, bounds=(0, upper), method="bounded",
                                   options={"xatol": 1e-12})
    tau = 0. if obj(0) <= fit.fun else float(fit.x)
    w = 1 / (v + tau)
    mu = (w * y).sum() / w.sum()
    s = np.sqrt(1 / w.sum())
    qh = (w * (y - mu) ** 2).sum() / (k - 1)
    sh = s * np.sqrt(max(1., qh))  # conservative modified Hartung-Knapp
    crit = stats.t.ppf(.975, k - 1)
    wf = 1 / v
    typical = (k - 1) / (wf.sum() - (wf ** 2).sum() / wf.sum())
    I2 = 100 * tau / (tau + typical)
    pi = stats.t.ppf(.975, k - 2) * np.sqrt(tau + s * s) if k >= 3 else np.nan
    return dict(K=k, beta=mu, SE=s, wald_low=mu - 1.96 * s,
                wald_high=mu + 1.96 * s, hk_low=mu - crit * sh,
                hk_high=mu + crit * sh, tau2=tau, I2=I2,
                p=2 * stats.norm.sf(abs(mu / s)),
                hk_p=2 * stats.t.sf(abs(mu / sh), k - 1),
                pi_low=mu - pi, pi_high=mu + pi)


def fe_pool(y, se):
    """Fixed-effect inverse-variance pool (S11b within-cohort stage 1)."""
    w = 1 / np.asarray(se, float) ** 2
    mu = float((w * y).sum() / w.sum())
    return mu, float(np.sqrt(1 / w.sum()))


def s11b_two_stage(q, eff='logR', se='SE'):
    """S11b overall pattern: within-origin FE pools -> cross-origin REML+HK.

    Returns (meta_reml dict, number of pooled cohort units).
    """
    units = []
    for origin, g in q.groupby('origin'):
        if len(g) == 1:
            units.append((g[eff].iloc[0], g[se].iloc[0], len(g)))
        else:
            mu, s = fe_pool(g[eff].to_numpy(), g[se].to_numpy())
            units.append((mu, s, len(g)))
    r = meta_reml([u[0] for u in units], [u[1] for u in units])
    return r, len(units)


def _n(q, col_options):
    for c in col_options:
        if c in q.columns:
            return int(q[c].sum())
    return 0


def pool_16s_two_stage(q, eff='eff', se='se'):
    """16S stratified pattern: within-origin REML -> cross-origin REML+HK."""
    q = q.copy()
    if not len(q):
        return dict(K=0)
    stage1 = []
    for origin, g in q.groupby('origin'):
        if len(g) == 1:
            stage1.append((g[eff].iloc[0], g[se].iloc[0], len(g)))
        else:
            r = meta_reml(g[eff].to_numpy(), g[se].to_numpy())
            stage1.append((r['beta'], r['SE'], len(g)))
    out = meta_reml([a for a, _, _ in stage1], [b for _, b, _ in stage1])
    out['K_cells'] = len(q)
    out['K_cohorts'] = len(stage1)
    out['n_case'] = _n(q, ['ncase', 'n_case'])
    out['n_ctrl'] = _n(q, ['ncontrol', 'n_ctrl'])
    out['positive'] = int((q[eff] > 0).sum())
    out['negative'] = int((q[eff] < 0).sum())
    out['ids'] = ';'.join(q['id'])
    return out


def pool_joint(q16, qsg, eff='eff', se='se'):
    """Joint pattern: 16S origin-nested stage-1 estimates pooled with
    individual shotgun cells via plain REML (each shotgun cell is an
    independent cohort)."""
    st1 = []
    for origin, g in q16.groupby('origin'):
        if len(g) == 1:
            st1.append((g[eff].iloc[0], g[se].iloc[0]))
        else:
            r = meta_reml(g[eff].to_numpy(), g[se].to_numpy())
            st1.append((r['beta'], r['SE']))
    yy = [a for a, _ in st1] + qsg[eff].tolist()
    ss = [b for _, b in st1] + qsg[se].tolist()
    if not yy:
        return dict(K=0)
    pj = meta_reml(yy, ss)
    pj['K_cells'] = len(q16) + len(qsg)
    pj['K_units'] = len(yy)
    pj['n_case'] = _n(q16, ['ncase', 'n_case']) + _n(qsg, ['ncase', 'n_case'])
    pj['n_ctrl'] = _n(q16, ['ncontrol', 'n_ctrl']) + _n(qsg, ['ncontrol', 'n_ctrl'])
    return pj


def meta_reg_qm(y, se, X):
    """REML meta-regression with omnibus Q_M over non-intercept coefficients."""
    y = np.asarray(y, float)
    v = np.asarray(se, float) ** 2
    X = np.asarray(X, float)
    k, p = X.shape

    def solve(tau):
        w = 1 / (v + tau)
        inv = np.linalg.inv(X.T @ (w[:, None] * X))
        b = inv @ (X.T @ (w * y))
        res = y - X @ b
        return w, inv, b, res

    def objective(tau):
        w, inv, b, res = solve(tau)
        return .5 * (np.log(v + tau).sum() - np.linalg.slogdet(inv)[1]
                     + (w * res ** 2).sum())

    fit = optimize.minimize_scalar(objective, bounds=(0, max(1., np.var(y) * 10)),
                                   method='bounded')
    tau = 0. if objective(0) <= fit.fun else fit.x
    w, inv, b, res = solve(tau)
    qm = float(b[1:] @ np.linalg.solve(inv[1:, 1:], b[1:]))
    return dict(tau2=tau, Q_M=qm, Q_M_df=p - 1,
                Q_M_p=float(stats.chi2.sf(qm, p - 1)), beta=b, covb=inv, K=k)


def r2_meta(tau2_null, tau2_resid):
    """Proportion of between-cell variance explained by a moderator model."""
    if not np.isfinite(tau2_null) or tau2_null <= 0:
        return np.nan
    return (tau2_null - tau2_resid) / tau2_null
