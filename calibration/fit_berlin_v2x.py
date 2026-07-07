# fit_berlin_v2x.py
# 從 Berlin V2X 公開資料集 (Hernangomez et al., VTC2023-Spring 2023, Fraunhofer HHI)
# 的 cellular trace 擬合 TOA-S 合成 workload 的參數對照值,供 §VI.F (parameter verification) 使用。
# 不重跑模擬:只輸出 measured range,與各腳本使用值 (6.2/6.4/6.5) 並列。
#
# 擬合對象:
#   sigma_resid  : RSRP 去趨勢殘差 std (平穩擾動幅度,對應 AR(1) stationary std)
#   rho          : 殘差 lag-1 自相關 (1 Hz 取樣 => 1 epoch = 1 s)
#   sigma_innov  : AR(1) innovation std,即 std(x_t - rho * x_{t-1})
#   handover     : PCell cell-identity 轉換頻率 (churn 數量級參考,不做定量映射)
#   RTT          : ping p50/p95/p99,僅取 measured_qos == 'delay' 的 unloaded 量測
#                  (datarate 飽和測試期間的 ping 含 bufferbloat,不能當 signaling anchor)
#
# 正規化:模擬的 valuation 在 [0,1],RSRP 以 3GPP 報告範圍 [-140, -44] dBm
# (TS 36.133) 線性映射到 [0,1],span = 96 dB => sigma_norm = sigma_dB / 96。
# 選這個 span 的理由:端點由 spec 定義,不引入資料相依的任意選擇。
#
# 去趨勢:rolling median。窗寬決定「慢速路損/遮蔽漂移」與「快速擾動」的切分,
# 主設定 31 s,並報 11/61 s 敏感度。慢速漂移對應模擬中 mu 的緩慢變化 (合法的
# valuation 變動),快速擾動才是 stabilizer 要吸收的 noise。

import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "Berlin V2X-dataset", "cellular_dataframe.parquet")
OUT_JSON = os.path.join(HERE, "berlin_v2x_fitted.json")

RSRP_MIN, RSRP_MAX = -140.0, -44.0   # 3GPP TS 36.133 reporting range
SPAN_DB = RSRP_MAX - RSRP_MIN        # 96 dB
WINDOWS = [11, 31, 61]               # rolling-median 窗寬 (s),主設定 31
MIN_CHUNK = 300                      # 短於 300 s 的連續段不進統計

# 模擬腳本實際使用值 (對照欄;來源:6.2.py:31, 6.4.py:48-52, 6.5.py:38-39)
SIM_VALUES = {
    "6.5 office":       {"rho": 0.90, "sigma_innov": 0.010, "sigma_stat": 0.023},
    "6.4 high-density": {"rho": 0.95, "sigma_innov": 0.020, "sigma_stat": 0.064},
    "6.2 eps-sweep":    {"rho": 0.00, "sigma_innov": 0.050, "sigma_stat": 0.050},
}


def contiguous_chunks(ts_ns, x):
    """依 1 s 網格切連續段;RSRP NaN 先補 <=3 s 的洞,剩餘 NaN 處再切。"""
    dt = np.diff(ts_ns) / 1e9  # ns -> s
    breaks = np.where(dt != 1.0)[0] + 1
    for seg in np.split(np.arange(len(x)), breaks):
        if len(seg) < MIN_CHUNK:
            continue
        s = pd.Series(x[seg]).interpolate(limit=3, limit_area="inside")
        v = s.to_numpy()
        nan_breaks = np.where(np.isnan(v[:-1]) != np.isnan(v[1:]))[0] + 1
        for sub in np.split(np.arange(len(v)), nan_breaks):
            if len(sub) >= MIN_CHUNK and not np.isnan(v[sub[0]]):
                yield v[sub]


def fit_chunk(v_norm, window):
    """單一連續段:去趨勢 -> (sigma_resid, rho, sigma_innov)。"""
    s = pd.Series(v_norm)
    trend = s.rolling(window, center=True, min_periods=window // 2 + 1).median()
    r = (s - trend).to_numpy()
    r = r[~np.isnan(r)]
    if len(r) < MIN_CHUNK:
        return None
    sigma_resid = float(np.std(r, ddof=1))
    rho = float(np.corrcoef(r[1:], r[:-1])[0, 1])
    innov = r[1:] - rho * r[:-1]
    sigma_innov = float(np.std(innov, ddof=1))
    # 未去趨勢的 lag-1 (上界參考:含慢速漂移的總體時間相關)
    return sigma_resid, rho, sigma_innov


def q(a, ps=(25, 50, 75)):
    return [round(float(np.percentile(a, p)), 4) for p in ps]


def main():
    cols = ["device", "operator", "measurement", "measured_qos",
            "PCell_RSRP_max", "ping_ms", "PCell_Cell_Identity"]
    df = pd.read_parquet(DATA, columns=cols).reset_index().sort_values("timestamp")

    rsrp = df["PCell_RSRP_max"].to_numpy(dtype=float)
    rsrp[(rsrp < RSRP_MIN) | (rsrp > RSRP_MAX)] = np.nan  # 報告範圍外視為無效樣本
    df["rsrp_norm"] = (rsrp - RSRP_MIN) / SPAN_DB

    # --- RSRP 擬合:58 條 (device, measurement) 序列 -> 連續段 -> 每段統計 ---
    per_window = {w: {"sigma_resid": [], "rho": [], "sigma_innov": []} for w in WINDOWS}
    raw_rho = []
    n_chunks = 0
    for (_, _), g in df.groupby(["device", "measurement"]):
        ts_ns = g["timestamp"].astype("int64").to_numpy()
        xn = g["rsrp_norm"].to_numpy()
        for chunk in contiguous_chunks(ts_ns, xn):
            n_chunks += 1
            d = chunk - np.mean(chunk)
            raw_rho.append(float(np.corrcoef(d[1:], d[:-1])[0, 1]))
            for w in WINDOWS:
                out = fit_chunk(chunk, w)
                if out:
                    per_window[w]["sigma_resid"].append(out[0])
                    per_window[w]["rho"].append(out[1])
                    per_window[w]["sigma_innov"].append(out[2])

    # --- Handover:cell identity 轉換 ---
    ho_per_min, ho_gap_s = [], []
    for (_, _), g in df.groupby(["device", "measurement"]):
        c = g["PCell_Cell_Identity"].dropna()
        if len(c) < MIN_CHUNK:
            continue
        change = c.ne(c.shift()).to_numpy()
        change[0] = False
        n_ho = int(change.sum())
        dur_min = (g["timestamp"].iloc[-1] - g["timestamp"].iloc[0]).total_seconds() / 60.0
        ho_per_min.append(n_ho / dur_min)
        t_ho = c.index[change]
        if n_ho >= 2:
            gaps = np.diff(g.loc[t_ho, "timestamp"].astype("int64").to_numpy()) / 1e9
            ho_gap_s.extend(gaps.tolist())

    # --- RTT:unloaded ping ---
    ping = df.loc[df["measured_qos"] == "delay", "ping_ms"].dropna()
    rtt = {f"p{p}": round(float(np.percentile(ping, p)), 1) for p in (50, 90, 95, 99)}

    result = {
        "dataset": "Berlin V2X (Hernangomez et al., VTC2023-Spring; Fraunhofer HHI), cellular_dataframe.parquet",
        "n_rows": int(len(df)),
        "n_series": int(df.groupby(["device", "measurement"]).ngroups),
        "n_chunks": n_chunks,
        "sampling_s": 1.0,
        "normalization": f"RSRP mapped to [0,1] over 3GPP reporting range [{RSRP_MIN:.0f},{RSRP_MAX:.0f}] dBm (span {SPAN_DB:.0f} dB)",
        "rsrp_fit_by_window": {
            str(w): {k: {"p25/p50/p75": q(v)} for k, v in per_window[w].items()}
            for w in WINDOWS
        },
        "raw_lag1_autocorr_p25/p50/p75": q(raw_rho),
        "handover": {
            "events_per_min_p25/p50/p75": q(ho_per_min),
            "inter_arrival_s_p25/p50/p75": q(ho_gap_s),
            "n_events": len(ho_gap_s),
        },
        "rtt_ms_unloaded": {**rtt, "n": int(len(ping))},
        "sim_values_for_comparison": SIM_VALUES,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(result, f, indent=2)

    # --- 給 worklog / Table 用的摘要 ---
    print(f"series={result['n_series']}  chunks={n_chunks}  rows={result['n_rows']}")
    print(f"normalization: span {SPAN_DB:.0f} dB -> sigma_norm = sigma_dB/{SPAN_DB:.0f}")
    for w in WINDOWS:
        pw = per_window[w]
        print(f"\n[window {w:>2d}s]  (p25 / p50 / p75 across {len(pw['rho'])} chunks)")
        for k in ("sigma_resid", "sigma_innov", "rho"):
            a, b, c = q(pw[k])
            db = f"  ({a*SPAN_DB:.2f} / {b*SPAN_DB:.2f} / {c*SPAN_DB:.2f} dB)" if k != "rho" else ""
            print(f"  {k:<12s}: {a:.4f} / {b:.4f} / {c:.4f}{db}")
    a, b, c = q(raw_rho)
    print(f"\nraw lag-1 autocorr (no detrend): {a:.4f} / {b:.4f} / {c:.4f}")
    print(f"handover: {q(ho_per_min)} events/min, inter-arrival {q(ho_gap_s)} s, n={len(ho_gap_s)}")
    print(f"RTT unloaded (n={len(ping)}): " + "  ".join(f"{k}={v}ms" for k, v in rtt.items()))
    print("\nsim values:", json.dumps(SIM_VALUES, indent=2))
    print(f"\nwrote {OUT_JSON}")


if __name__ == "__main__":
    main()
