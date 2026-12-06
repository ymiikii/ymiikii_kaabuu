import pandas as pd, numpy as np
df = pd.read_pickle("/tmp/claude-0/s/709330790282/scratchpad/accel/events_typed.pkl")
big = df[df.r0 <= -0.10].copy()
a = big[big.型 == "加速"]
print("== 当日-10%以下の加速型: 日付の集中 ==")
vc = a.date.value_counts()
print("上位10日:", [(str(d.date()), n) for d, n in vc.head(10).items()])
print("上位10日の割合: %.0f%%" % (vc.head(10).sum() / len(a) * 100))
# 局面(20日以上離れたら別局面)
dts = pd.Series(sorted(a.date.unique()))
ep = (dts.diff().dt.days > 20).cumsum(); epmap = dict(zip(dts, ep))
a = a.assign(ep=a.date.map(epmap))
print("局面数:", a.ep.nunique())
def stats(g):
    return f"件数{len(g)} 日数{g.date.nunique()} 底{g.is_bottom.mean()*100:.0f}% 20日後{g.ret20.mean()*100:+.1f}% プラス{(g.ret20>0).mean()*100:.0f}%"
top = a.groupby("ep").size().sort_values(ascending=False)
for n in (0, 1, 3):
    keep = a[~a.ep.isin(top.index[:n])]
    print(f"件数上位{n}局面を除く:", stats(keep))
# 日付単位(1日1票)
dd = a.groupby("date").agg(bottom=("is_bottom", "mean"), r20=("ret20", "mean"))
print("日付単位(1日1票): 底%.0f%% 20日後%+.1f%% (日数%d)" % (dd.bottom.mean()*100, dd.r20.mean()*100, len(dd)))
print("\n== 同じ日の銘柄どうしの比較(当日-10%以下、加速型と非加速型が両方いる日) ==")
both = big.groupby("date").型.apply(lambda s: (s == "加速").any() and (s != "加速").any())
b = big[big.date.isin(both[both].index)]
g = b.assign(acc=b.型 == "加速").groupby(["date", "acc"]).agg(bottom=("is_bottom", "mean"), r20=("ret20", "mean")).unstack()
diff_b = (g["bottom"][True] - g["bottom"][False]); diff_r = (g["r20"][True] - g["r20"][False])
print("日数:", len(g), " 加速-非加速 の差: 底 %+.1fpt (加速が上回った日 %.0f%%) / 20日後 %+.1fpt" %
      (diff_b.mean()*100, (diff_b > 0).mean()*100, diff_r.mean()*100))
rng = np.random.default_rng(0)
bs = [diff_r.sample(len(diff_r), replace=True, random_state=rng.integers(1e9)).mean() for _ in range(2000)]
print("20日後の差の95%%区間: %+.1f 〜 %+.1fpt" % (np.percentile(bs, 2.5)*100, np.percentile(bs, 97.5)*100))
print("\n== 個別要因の加速(その日の-10%以下が5銘柄以下の日) ==")
cnt = df[df.r0 <= -0.10].groupby("date").size()
quiet = cnt[cnt <= 5].index
q = big[big.date.isin(quiet)]
print(q.groupby("型").apply(lambda g: pd.Series({"件数": len(g), "底%": round(g.is_bottom.mean()*100,1),
      "20日後%": round(g.ret20.mean()*100,2), "プラス%": round((g.ret20>0).mean()*100,1)})).to_string())
