import math
import numpy as np
import pandas as pd

from . import config as C
from . import metrics as M

EULER_GAMMA = 0.5772156649015329


def net_returns(res, tbill_daily: pd.Series, capital: float = C.CAPITAL) -> np.ndarray:
    idx = res.daily_net.index
    rf = tbill_daily.reindex(idx).ffill().bfill()
    margin = getattr(res, "daily_margin", pd.Series(0.0, index=idx))
    fully_inv = getattr(res, "fully_invested", False)
    eq_net = M.compound_equity(res.daily_net, margin, rf, capital, fully_inv)
    r_net = M.daily_returns_from_equity(eq_net, capital)
    return r_net.to_numpy(dtype=float)


def excess_returns(res, tbill_daily: pd.Series, capital: float = C.CAPITAL) -> np.ndarray:
    idx = res.daily_net.index
    rf = tbill_daily.reindex(idx).ffill().bfill().to_numpy(dtype=float)
    return net_returns(res, tbill_daily, capital) - rf


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    )


def _sample_skew_kurt(x: np.ndarray) -> tuple:
    n = len(x)
    xc = x - x.mean()
    m2 = float(np.mean(xc ** 2))
    if m2 <= 0.0 or n < 4:
        return 0.0, 3.0
    m3 = float(np.mean(xc ** 3))
    m4 = float(np.mean(xc ** 4))
    g3 = math.sqrt(n * (n - 1)) / (n - 2) * (m3 / (m2 ** 1.5))
    g4_ex = ((n - 1) / ((n - 2) * (n - 3))) * ((n + 1) * (m4 / (m2 ** 2) - 3.0) + 6.0)
    return float(g3), float(g4_ex + 3.0)


def _stationary_bootstrap_indices(T: int, B: int, avg_block_len: int, rng: np.random.Generator) -> np.ndarray:
    p = 1.0 / avg_block_len
    idx = np.empty((B, T), dtype=np.int32)
    idx[:, 0] = rng.integers(0, T, size=B)
    resets = rng.random((B, T - 1)) < p
    jumps = rng.integers(0, T, size=(B, T - 1))
    for t in range(1, T):
        idx[:, t] = np.where(resets[:, t - 1], jumps[:, t - 1], (idx[:, t - 1] + 1) % T)
    return idx


def _circular_block_indices(T: int, B: int, block_len: int, rng: np.random.Generator) -> np.ndarray:
    n_blocks = int(np.ceil(T / block_len))
    starts = rng.integers(0, T, size=(B, n_blocks))
    offsets = np.arange(block_len, dtype=np.int32)
    return (starts[:, :, None] + offsets[None, None, :]).reshape(B, -1)[:, :T] % T


def _lw_se_hac(x: np.ndarray, y: np.ndarray, lags: int = 5) -> float:
    T = len(x)
    mx, my = x.mean(), y.mean()
    mx2, my2 = (x * x).mean(), (y * y).mean()
    sx = np.sqrt(max(mx2 - mx * mx, 1e-16))
    sy = np.sqrt(max(my2 - my * my, 1e-16))

    V = np.column_stack([x - mx, y - my, x * x - mx2, y * y - my2])
    Psi = (V.T @ V) / T
    for l in range(1, lags + 1):
        w = 1.0 - l / (lags + 1.0)
        G = (V[l:].T @ V[:-l]) / T
        Psi += w * (G + G.T)

    grad = np.array([
        mx2 / (sx ** 3),
        -my2 / (sy ** 3),
        -0.5 * mx / (sx ** 3),
        0.5 * my / (sy ** 3),
    ])
    var_diff = max(float(grad @ Psi @ grad) / T, 1e-16)
    return float(np.sqrt(C.TRADING_DAYS * var_diff))


def _lw_se_block_batch(xb: np.ndarray, yb: np.ndarray, block_len: int) -> np.ndarray:
    B, T = xb.shape
    K = T // block_len
    T_eff = K * block_len
    xb_e, yb_e = xb[:, :T_eff], yb[:, :T_eff]

    mx = xb.mean(axis=1, keepdims=True)
    my = yb.mean(axis=1, keepdims=True)
    mx2 = (xb * xb).mean(axis=1, keepdims=True)
    my2 = (yb * yb).mean(axis=1, keepdims=True)

    sx = np.sqrt(np.maximum(mx2 - mx * mx, 1e-16)).ravel()
    sy = np.sqrt(np.maximum(my2 - my * my, 1e-16)).ravel()

    v0 = (xb_e - mx).reshape(B, K, block_len).sum(axis=2)
    v1 = (yb_e - my).reshape(B, K, block_len).sum(axis=2)
    v2 = (xb_e * xb_e - mx2).reshape(B, K, block_len).sum(axis=2)
    v3 = (yb_e * yb_e - my2).reshape(B, K, block_len).sum(axis=2)

    zeta = np.stack([v0, v1, v2, v3], axis=2) / np.sqrt(block_len)
    Psi = np.einsum("bki,bkj->bij", zeta, zeta) / K
    grad = np.stack([
        mx2.ravel() / (sx ** 3),
        -my2.ravel() / (sy ** 3),
        -0.5 * mx.ravel() / (sx ** 3),
        0.5 * my.ravel() / (sy ** 3),
    ], axis=1)
    var_diff = np.maximum(np.einsum("bi,bij,bj->b", grad, Psi, grad) / T, 1e-16)
    return np.sqrt(C.TRADING_DAYS * var_diff)


def sharpe_ci_and_ledoit_wolf(
    x: np.ndarray,
    y: np.ndarray,
    B: int = 5000,
    block_len: int = 10,
    lags: int = 5,
    chunk: int = 1000,
    seed: int = 42,
    compare_bench: bool = True,
) -> dict:
    T = len(x)
    sx_hat = x.std(ddof=1)
    sr_x = float(np.sqrt(C.TRADING_DAYS) * x.mean() / sx_hat) if sx_hat > 0 else np.nan

    rng = np.random.default_rng(seed)
    sr_boot = []
    done = 0
    while done < B:
        m = min(chunk, B - done)
        idx = _stationary_bootstrap_indices(T, m, block_len, rng)
        xb = x[idx]
        std_b = xb.std(axis=1, ddof=1)
        sr_boot.append(np.where(std_b > 0, np.sqrt(C.TRADING_DAYS) * xb.mean(axis=1) / std_b, np.nan))
        done += m
    ci_low, ci_high = np.nanpercentile(np.concatenate(sr_boot), [2.5, 97.5])

    out = dict(
        sharpe_net=sr_x,
        ci_95_low=float(ci_low),
        ci_95_high=float(ci_high),
        diff_vs_bench=np.nan,
        lw_se=np.nan,
        lw_tstat=np.nan,
        lw_pval=np.nan,
    )
    if not compare_bench or np.isnan(sr_x):
        return out

    sr_y = float(np.sqrt(C.TRADING_DAYS) * y.mean() / y.std(ddof=1))
    diff_hat = sr_x - sr_y
    se_hat = _lw_se_hac(x, y, lags=lags)
    t_obs = abs(diff_hat) / se_hat

    exceed = 0
    done = 0
    while done < B:
        m = min(chunk, B - done)
        idx = _circular_block_indices(T, m, block_len, rng)
        xb, yb = x[idx], y[idx]
        sr_xb = np.sqrt(C.TRADING_DAYS) * xb.mean(axis=1) / np.maximum(xb.std(axis=1, ddof=1), 1e-16)
        sr_yb = np.sqrt(C.TRADING_DAYS) * yb.mean(axis=1) / np.maximum(yb.std(axis=1, ddof=1), 1e-16)
        se_b = _lw_se_block_batch(xb, yb, block_len)
        exceed += int(np.sum(np.abs((sr_xb - sr_yb) - diff_hat) / se_b >= t_obs))
        done += m

    out.update(
        diff_vs_bench=diff_hat,
        lw_se=se_hat,
        lw_tstat=diff_hat / se_hat,
        lw_pval=(1.0 + exceed) / (B + 1.0),
    )
    return out


def inference_table(
    results: list,
    bench_res,
    tbill_daily: pd.Series,
    sizing_label: str,
    B: int = 5000,
    block_len: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    y = excess_returns(bench_res, tbill_daily)
    rows = []
    for k, res in enumerate(results):
        x = excess_returns(res, tbill_daily)
        is_bench = (res.name == bench_res.name)
        stats = sharpe_ci_and_ledoit_wolf(
            x, y, B=B, block_len=block_len, seed=seed + k, compare_bench=not is_bench
        )
        rows.append(dict(strategy=res.name, sizing=sizing_label, benchmark=bench_res.name, **stats))
    return pd.DataFrame(rows)


def white_rc_and_hansen_spa(
    D: np.ndarray,
    names: list,
    B: int = 5000,
    block_len: int = 10,
    lags: int = 5,
    chunk: int = 500,
    seed: int = 42,
) -> dict:
    T, M_cnt = D.shape
    d_bar = D.mean(axis=0)

    D_c = D - d_bar
    omega2 = (D_c ** 2).mean(axis=0)
    for l in range(1, lags + 1):
        w = 1.0 - l / (lags + 1.0)
        omega2 += 2.0 * w * (D_c[l:] * D_c[:-l]).mean(axis=0)
    omega = np.sqrt(np.maximum(omega2, 1e-16))

    sqrt_T = math.sqrt(T)
    rc_obs = float(np.max(sqrt_T * d_bar))
    t_vec = sqrt_T * d_bar / omega
    spa_obs = float(max(0.0, np.max(t_vec)))

    best_rc_idx = int(np.argmax(d_bar))
    best_spa_idx = int(np.argmax(t_vec))

    thresh = -math.sqrt(2.0 * math.log(math.log(max(T, 3))))
    mu_c = np.where(t_vec <= thresh, d_bar, 0.0)
    mu_l = np.minimum(d_bar, 0.0)

    rng = np.random.default_rng(seed)
    rc_exceed = 0
    spa_l_exceed = 0
    spa_c_exceed = 0
    spa_u_exceed = 0

    done = 0
    while done < B:
        m = min(chunk, B - done)
        idx = _stationary_bootstrap_indices(T, m, block_len, rng)
        d_star = D[idx].mean(axis=1)
        centered = d_star - d_bar

        rc_exceed += int(np.sum(np.max(sqrt_T * centered, axis=1) >= rc_obs))
        spa_l_exceed += int(np.sum(np.maximum(0.0, np.max(sqrt_T * (centered + mu_l) / omega, axis=1)) >= spa_obs))
        spa_c_exceed += int(np.sum(np.maximum(0.0, np.max(sqrt_T * (centered + mu_c) / omega, axis=1)) >= spa_obs))
        spa_u_exceed += int(np.sum(np.maximum(0.0, np.max(sqrt_T * centered / omega, axis=1)) >= spa_obs))
        done += m

    return dict(
        num_models=M_cnt,
        best_model_mean=names[best_rc_idx],
        best_mean_diff_ann_pct=float(d_bar[best_rc_idx] * C.TRADING_DAYS * 100.0),
        best_model_tstat=names[best_spa_idx],
        spa_tstat=spa_obs,
        white_rc_pval=(1.0 + rc_exceed) / (B + 1.0),
        hansen_spa_l_pval=(1.0 + spa_l_exceed) / (B + 1.0),
        hansen_spa_c_pval=(1.0 + spa_c_exceed) / (B + 1.0),
        hansen_spa_u_pval=(1.0 + spa_u_exceed) / (B + 1.0),
    )


def data_snooping_table(
    universe: list,
    bench_res,
    tbill_daily: pd.Series,
    B: int = 5000,
    block_len: int = 10,
    lags: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    r_bench = net_returns(bench_res, tbill_daily)
    trend_only = [r for r in universe if ("Supertrend" in r.name or "EMA" in r.name)]
    subsets = [
        ("Full universe (16 rules)", universe),
        ("Trend-following rules (12 rules)", trend_only),
    ]
    rows = []
    k = 0
    for pool_label, pool in subsets:
        names = [r.name for r in pool]
        R_mat = np.column_stack([net_returns(r, tbill_daily) for r in pool])
        E_mat = np.column_stack([excess_returns(r, tbill_daily) for r in pool])

        d_tri = R_mat - r_bench[:, None]
        res_tri = white_rc_and_hansen_spa(d_tri, names, B=B, block_len=block_len, lags=lags, seed=seed + k)
        rows.append(dict(pool=pool_label, benchmark=bench_res.name, **res_tri))
        k += 1

        res_rf = white_rc_and_hansen_spa(E_mat, names, B=B, block_len=block_len, lags=lags, seed=seed + k)
        rows.append(dict(pool=pool_label, benchmark="91-day T-bill", **res_rf))
        k += 1

    return pd.DataFrame(rows)


def deflated_sharpe_table(universe: list, tbill_daily: pd.Series) -> pd.DataFrame:
    names = [r.name for r in universe]
    X = np.column_stack([excess_returns(r, tbill_daily) for r in universe])
    T, M_cnt = X.shape

    sr_daily = X.mean(axis=0) / np.maximum(X.std(axis=0, ddof=1), 1e-16)
    var_sr = float(np.var(sr_daily, ddof=1)) if M_cnt > 1 else 0.0
    sr0_daily = math.sqrt(var_sr) * (
        (1.0 - EULER_GAMMA) * _norm_ppf(1.0 - 1.0 / M_cnt)
        + EULER_GAMMA * _norm_ppf(1.0 - 1.0 / (M_cnt * math.e))
    ) if M_cnt > 1 else 0.0

    rows = []
    for k, name in enumerate(names):
        g3, g4 = _sample_skew_kurt(X[:, k])
        sr_k = float(sr_daily[k])
        denom = math.sqrt(max(1.0 - g3 * sr_k + ((g4 - 1.0) / 4.0) * (sr_k ** 2), 1e-16))
        z = ((sr_k - sr0_daily) * math.sqrt(T - 1)) / denom
        rows.append(dict(
            strategy=name,
            num_trials=M_cnt,
            sharpe_ann=sr_k * math.sqrt(C.TRADING_DAYS),
            skewness=g3,
            kurtosis=g4,
            expected_max_sr_ann=sr0_daily * math.sqrt(C.TRADING_DAYS),
            dsr_zstat=z,
            dsr_prob=_norm_cdf(z),
        ))
    return pd.DataFrame(rows)