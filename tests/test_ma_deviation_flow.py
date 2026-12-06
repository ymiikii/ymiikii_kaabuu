"""ma_deviation_flow: ret / vr の定義と条件判定を合成データで確認"""
import numpy as np
import pandas as pd

from backtest.strategies.ma_deviation_confirm import MADeviationConfirm
from backtest.strategies.ma_deviation_flow import MADeviationFlow, flow_features


def frame(closes, vols=None, lows=None, opens=None):
    idx = pd.bdate_range("2024-01-01", periods=len(closes))
    c = pd.Series(closes, idx, dtype=float)
    o = pd.Series(opens if opens is not None else closes, idx, dtype=float)
    lo = pd.Series(lows if lows is not None else np.minimum(o, c), idx, dtype=float)
    v = pd.Series(vols if vols is not None else [1e6] * len(closes), idx, dtype=float)
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c), "Low": lo, "Close": c, "Volume": v})


def sig(df, **kw):
    kw = {"ma": 3, **kw}
    s = MADeviationFlow(threshold=-0.20, **kw).signals(df)
    return list(np.flatnonzero(s["entry"].to_numpy()))


def test_vr_excludes_today_and_uses_median():
    # 過去20日: 19日が 100、1日だけ 10000(平均なら引っぱられるが中央値は 100)
    vols = [100] * 10 + [10000] + [100] * 9 + [500]
    df = frame([100] * 21, vols)
    ret, vr = flow_features(df, n=20)
    assert vr.iloc[20] == 5.0                       # 500 / 中央値100(当日 500 は分母に入らない)
    assert np.isnan(vr.iloc[10])                   # 過去が16日未満は欠損


def test_vr_clip_and_zero_volume():
    vols = [100] * 20 + [100000]
    _, vr = flow_features(frame([100] * 21, vols), n=20, clip=20)
    assert vr.iloc[20] == 20.0
    vols = [0] * 4 + [100] * 16 + [300]             # 出来高0は欠損扱い(中央値に入れない)
    _, vr = flow_features(frame([100] * 21, vols), n=20)
    assert vr.iloc[20] == 3.0


def test_ret_definition():
    ret, _ = flow_features(frame([100, 90, 99]))
    assert np.isclose(ret.iloc[1], -0.10) and np.isclose(ret.iloc[2], 0.10)


# ma=3: 日25 に 100→70 (ret -30%, dev -22%) で t0
N = 30
CL = [100.0] * 25 + [70.0] * 5


def vols_at(v25):
    v = [100.0] * N
    v[25] = v25
    return v


def test_default_equals_confirm():
    df = frame(CL, vols_at(300))
    a = MADeviationConfirm(ma=3, threshold=-0.20).signals(df)
    b = MADeviationFlow(ma=3, threshold=-0.20).signals(df)
    assert (a["entry"] == b["entry"]).all() and np.allclose(a["score"], b["score"], equal_nan=True)


def test_conditions():
    df = frame(CL, vols_at(300))                    # ret -30%, vr 3
    assert sig(df) == [25]
    assert sig(df, flow_ret=-0.10) == [25]
    assert sig(df, flow_ret=-0.40) == []
    assert sig(df, flow_vr=3.0) == [25]
    assert sig(df, flow_vr=3.1) == []
    assert sig(df, flow_ret=-0.10, flow_vr=2.0) == [25]
    assert sig(df, flow_ret=-0.10, flow_vr=4.0) == []
    # 逆の対照: NOT(ret<=x かつ vr>=k)
    assert sig(df, flow_ret=-0.10, flow_vr=2.0, flow_invert=True) == []
    assert sig(df, flow_ret=-0.10, flow_vr=4.0, flow_invert=True) == [25]
    # 極端な大商いの除外
    assert sig(df, vr_cap=3.0) == []
    assert sig(df, vr_cap=5.0) == [25]


def test_score_modes():
    df = frame(CL, vols_at(300))
    s = MADeviationFlow(ma=3, threshold=-0.20, score="vr").signals(df)["score"]
    assert np.isclose(s.iloc[25], 3.0)
    s = MADeviationFlow(ma=3, threshold=-0.20, score="ret").signals(df)["score"]
    assert np.isclose(s.iloc[25], 0.30)
    s = MADeviationFlow(ma=3, threshold=-0.20, score="-vr").signals(df)["score"]
    assert np.isclose(s.iloc[25], -3.0)


def test_reentry_after_stop():
    # t0=25 (70) → 日26 寄り 70 で買い → 日27 安値 60 で損切り
    # ma=10 で乖離率は日25 -27.8% / 日27 -33% / 日28 -35.7%
    # 日28: 終値 60→55 (ret -8.3%)・出来高 300(vr 3)で、乖離率はまだ -20% 以下 → 日28 にシグナル
    cl = [100.0] * 25 + [70, 70, 60, 55, 55, 55]
    v = [100.0] * 31
    v[28] = 300
    df = frame(cl, v)
    assert sig(df, ma=10) == [25]
    assert sig(df, ma=10, reentry=True) == [25, 28]
    # 乖離率 -20% 以下の期間が終わっていたら買わない(ma=3 では日26 に -12.5% に戻る)
    assert sig(df, ma=3, reentry=True) == [25]
    # 損切りが起きなければ買い直しはない
    cl2 = [100.0] * 25 + [70, 70, 68, 66, 66, 66]
    df2 = frame(cl2, v)
    assert sig(df2, ma=10, reentry=True) == [25]
