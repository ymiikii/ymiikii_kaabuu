import pandas as pd, numpy as np
df = pd.read_pickle("/tmp/claude-0/s/709330790282/scratchpad/accel/events.pkl")
k = 1.5
acc = (df.r2 <= -0.01) & (df.r1 <= k * df.r2) & (df.r0 <= k * df.r1)          # 加速: |r2|<|r1|<|r0| (1.5倍ずつ)
dec = (df.r0 <= -0.01) & (df.r1 <= k * df.r0) & (df.r2 <= k * df.r1)          # 減速: |r2|>|r1|>|r0|
one = (df.r1 > -0.01) & (df.r2 > -0.01)                                        # 単発: 前2日はほぼ下げなし
df["型"] = np.select([acc, dec, one], ["加速", "減速", "単発"], "その他")
df["累計3日"] = pd.cut(df.cum3, [-1, -0.30, -0.20, -0.15, -0.10, 0], labels=["-30%以下", "-30〜-20%", "-20〜-15%", "-15〜-10%", "-10%超"])
def summ(g):
    return pd.Series({"件数": len(g), "日数": g.date.nunique(),
        "底になった%": round(g.is_bottom.mean()*100, 1), "底±3%以内%": round(g.near_bottom.mean()*100, 1),
        "その後の追加下落(中央値)%": round(g.further_dd.median()*100, 1),
        "5日後%": round(g.ret5.mean()*100, 2), "20日後%": round(g.ret20.mean()*100, 2),
        "20日後プラス%": round((g.ret20 > 0).mean()*100, 1)})
pd.set_option("display.width", 250)
order = ["加速", "減速", "単発", "その他"]
print("== 型別(全体) =="); print(df.groupby("型").apply(summ).loc[order].to_string())
print("\n== 累計3日下落率をそろえて比較 ==")
t = df[df.累計3日 != "-10%超"].groupby(["累計3日", "型"], observed=True).apply(summ)
print(t[t.件数 >= 30].to_string())
# 当日下落率の大きさをそろえた比較(r0 の帯)
df["当日"] = pd.cut(df.r0, [-1, -0.10, -0.07, -0.05, -0.03], labels=["-10%以下", "-10〜-7%", "-7〜-5%", "-5〜-3%"])
print("\n== 当日下落率をそろえて比較 ==")
u = df.groupby(["当日", "型"], observed=True).apply(summ); print(u[u.件数 >= 30].to_string())
# 乖離率 -20% 以下の状態に限定
print("\n== 25日乖離率 -20%以下の日に限定 ==")
s = df[df.dev <= -0.20]; print(s.groupby("型").apply(summ).loc[order].to_string())
df.to_pickle("/tmp/claude-0/s/709330790282/scratchpad/accel/events_typed.pkl")
