# 乖離率-20%後の「第2シグナル」候補(提案者)

## 0. 共通の枠組み(全案で共通の書き方)

```python
o, h, l, c, v = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]
ma25 = c.rolling(25).mean()
dev  = c / ma25 - 1
hit  = (dev <= -0.20) & (dev.shift(1) > -0.20)      # 第1シグナル(到達初日 t0)
grp  = hit.cumsum()                                  # イベント番号
days_since = df.groupby(grp).cumcount()              # t0 で 0
armed = (grp > 0) & (days_since >= D0) & (days_since <= N)   # D0=0 なら t0 当日も可、D0=1 なら翌日以降
sig   = ...                                          # 各案の第2シグナル(当日終値までの情報のみ)
cand  = armed & sig
entry = cand & (cand.astype(int).groupby(grp).cumsum() == 1)  # 1イベント1回だけ
# 翌営業日寄りで約定(既存 engine の entry_timing のまま)
```

補助列:
```python
tr  = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
atr = tr.rolling(14).mean()
rng = (h - l).replace(0, np.nan)
clv = (c - l) / rng                                   # 引け位置 0=安値引け, 1=高値引け
low_since = l.groupby(grp).cummin()                   # t0 以降の最安値
dev_min   = dev.groupby(grp).cummin()                 # t0 以降の最小乖離率
tp  = topix_1306_close.reindex(df.index).ffill()      # TOPIX 代替(1306)
```

検証時の共通注意:
- 「乖離率が -20% より上に戻ったら待機解除」(例: dev > -0.10 で解除)のオプションも比較する。
- 第2シグナル待ちは寄り値が t0 より高くなりやすい。エントリー価格基準の -10% 損切りは、t0 安値より下に置かれる位置関係になるか確認(案 A3 と相性)。
- 案ごとにパラメータ 2〜3 点程度に絞り、期間分割(2010-17 / 2018-26)で安定性を見る(過学習防止)。
- score は従来通り -dev(t0 時点 or 当日)。当日 dev を使うか t0 の dev を使うかも比較点。

弱点の記号: **【弱点1】** 到達初日に買って落ち続け損切り / **【弱点2】** 個別悪材料株を拾う

---

## A1. 前日高値更新(フォロースルー確認)

- 狙い: 下落中は「前日高値を終値で超える日」がほぼ出ない。終値が前日高値を上回る=売り圧力が一巡し買い手が主導権を取った最初の証拠。11-05 全敗 / 11-06 ほぼ全勝の事例のように、底打ち翌日以降を取る発想そのもの。**【弱点1】に直接効く**。
- 定義:
  - 基本: `sig = c > h.shift(1)`
  - 強化版: `sig = c > h.rolling(k).max().shift(1)`(k日高値更新)
  - 陽線条件付: `sig = (c > h.shift(1)) & (c > o)`
- パラメータ: k ∈ {1, 2, 3}、D0 ∈ {0, 1}
- 待機 N: 5〜10 営業日(目安 7)
- 根拠: 経験則(ラリー・ウィリアムズ等の「反転確認」、日本の個人投資家の「前日高値を抜いたら買い」)。Connors の RSI(2) 系でも「弱いシグナルは反発確認(RSI>50)を待つ」フィルタが紹介されている(StockCharts ChartSchool "RSI(2)" https://chartschool.stockcharts.com/table-of-contents/trading-strategies-and-models/trading-strategies/rsi-2 )。
- 副作用: 取引回数はおおむね 5〜7 割程度に減る見込み(V字で即日戻すものは k=1 でも拾える)。エントリー価格が t0 終値より数%高くなり、利確 +30% 到達までの距離が伸びる。窓を開けて急騰するケースは取り逃す。

## A2. 乖離率の底打ち改善(下げ止まり)

- 狙い: t0 以降の最小乖離率からの戻り幅で「下げが止まった」ことを連続量で測る。単日パターンより頑健でパラメータが1つで済む。**【弱点1】**。
- 定義:
  - `sig = (dev - dev_min) >= d`
  - 変形(上抜け型): `sig = (dev > th) & (dev.shift(1) <= th)`(例 th=-0.20 を下から上へ戻った日)
- パラメータ: d ∈ {0.02, 0.04, 0.06, 0.08}(乖離率のポイント差)、th ∈ {-0.20, -0.15}
- 待機 N: 10〜15(底打ちまで時間がかかる銘柄を許容)
- 根拠: 経験則(乖離率の「反転」を買いサインとする国内の定番手法)。理論的には短期リバーサル(1週〜1か月の負け組の反発、TSE でも確認: "Return reversals in the Tokyo Stock Exchange: A test of stock market overreaction" https://ideas.repec.org/a/eee/japwor/v9y1997i3p363-384.html )の「反発開始」を待つ形。
- 副作用: d が大きいほど取引回数減・エントリー価格上昇。d=0.04 で回数 6 割前後と想定。MA 自体が下がり続けるので、価格が横ばいでも dev は改善する点に注意(=時間経過でも条件成立しうる。むしろ「投げ一巡」の代理になる)。

## A3. 安値更新の停止(k日間 新安値なし)

- 狙い: t0 以降の最安値を k 日間割り込まない=セリング一巡。エントリー直前の安値が明確になり、損切り -10% がその安値より下に置かれやすい。**【弱点1】**。
- 定義:
  - `sig = (low_since == low_since.shift(k)) & (days_since >= k)`(直近 k 日で最安値更新なし)
  - 安値切り上げ型: `sig = (l > l.shift(1)) & (l.shift(1) > l.shift(2))`
- パラメータ: k ∈ {2, 3, 4, 5}
- 待機 N: 10〜15
- 根拠: 経験則(ダウ理論の安値切り上げ、「二番底」確認)。
- 副作用: k が大きいほど遅れ、反発初動を逃しやすい(k=5 でエントリーが底から +5〜10% になる例も)。回数は k=3 で 5 割程度か。A1 と組み合わせると「安値更新停止+高値更新」で精度は上がるが回数はさらに減る。

## A4. 短期オシレーターの売られすぎからの反転(RSI(2)/RSI(3)、ストキャス、ウィリアムズ%R)

- 狙い: 「売られすぎ水準にいる」ことは乖離率-20%でほぼ自明なので、水準ではなく**売られすぎ圏からの抜け出し(フック)**を使う。**【弱点1】**。
- 定義(Wilder 型 RSI):
  ```python
  def rsi(c, n):
      d = c.diff(); up = d.clip(lower=0); dn = -d.clip(upper=0)
      au = up.ewm(alpha=1/n, adjust=False).mean(); ad = dn.ewm(alpha=1/n, adjust=False).mean()
      return 100 - 100 / (1 + au / ad)
  r = rsi(c, 2)
  sig = (r.rolling(m).min().shift(1) < lo) & (r > hi)          # 例 lo=5, hi=30〜50
  # ストキャス(14,3,3)
  k_ = 100 * (c - l.rolling(14).min()) / (h.rolling(14).max() - l.rolling(14).min())
  K = k_.rolling(3).mean(); Dd = K.rolling(3).mean()
  sig_st = (K > Dd) & (K.shift(1) <= Dd.shift(1)) & (Dd.shift(1) < 20)
  # ウィリアムズ%R(10)
  wr = -100 * (h.rolling(10).max() - c) / (h.rolling(10).max() - l.rolling(10).min())
  sig_wr = (wr.shift(1) < -90) & (wr > -70)
  ```
- パラメータ: RSI 期間 {2, 3}、lo {5, 10}、hi {30, 50, 70}、m {3}
- 待機 N: 5〜10
- 根拠: Connors & Alvarez『Short Term Trading Strategies That Work』(2008)の RSI(2)。StockCharts は「RSI(2)<5 の弱いシグナルは RSI(2)>50 を待つ」フィルタを紹介(上記 URL)。ストキャス・%R は国内個人投資家の定番(経験則)。※RSI(2) は本来「上昇トレンド中の押し目」用で、乖離率-20%の暴落局面での有効性は未検証。
- 副作用: RSI(2)>50 は実質「前日比大きめの陽線」なので A1 と重複しやすい。どれか1つに絞って比較するのが良い。回数は 5〜8 割。

## A5. ボリンジャーバンド -2σ(-3σ)内への回帰

- 狙い: バンドウォーク(-2σ に沿って下げ続ける)を避け、バンド外→バンド内に戻った日=下落の勢いが失速した日を買う。**【弱点1】**。
- 定義:
  ```python
  mid = c.rolling(20).mean(); sd = c.rolling(20).std()
  lb = mid - z * sd
  sig = (c > lb) & (c.shift(1) <= lb.shift(1))
  ```
- パラメータ: z ∈ {2.0, 2.5, 3.0}、期間 {20, 25}
- 待機 N: 5〜10
- 根拠: John Bollinger の解説(バンド外の終値は継続シグナルにもなり、バンド内回帰を確認する使い方)。国内では「-2σ タッチで逆張り、バンドウォークに注意」が定番(経験則)。
- 副作用: 暴落時は σ 自体が急拡大しバンドが下に逃げるため、早めに条件成立しやすい(=確認として弱い可能性)。z=3 にすると回数は大きく減る。

## A6. 陽線包み足 / 切り込み線(強気反転足)

- 狙い: 前日陰線の実体を当日陽線が包む(または半値以上切り込む)=売り方の一日分の成果を買い方が帳消し。**【弱点1】**。
- 定義:
  ```python
  prev_bear = c.shift(1) < o.shift(1)
  engulf = prev_bear & (c > o) & (o <= c.shift(1)) & (c >= o.shift(1))
  piercing = prev_bear & (o < l.shift(1)) & (c > (o.shift(1) + c.shift(1)) / 2) & (c < o.shift(1))  # 切り込み線
  body_ok = (c - o) >= b * atr                                         # 実体の大きさ下限
  sig = (engulf | piercing) & body_ok
  ```
- パラメータ: b ∈ {0, 0.5, 1.0}、包み足のみ/切り込み線込み
- 待機 N: 5〜10
- 根拠: 酒田五法・本間宗久系の定番。Bulkowski の統計(thepatternsite.com、例 https://www.thepatternsite.com/CandleReverse.html )では多くのローソク足の反転率は 50〜60% 台で優位性は小さいとされる。経験則寄り。
- 副作用: 発生頻度が低め(N=10 でもイベントの 3〜5 割程度しか成立しない可能性)。取引回数は大幅減。

## A7. 長い下ヒゲ・ハンマー(引け位置 CLV)

- 狙い: 日中に安値を掘ったが買い戻されて高い位置で引けた=投げを吸収する買い手の存在。値幅が ATR に比べて大きい日に限定するとクライマックス的な意味が強まる。**【弱点1】**(状況により【弱点2】にも少し:悪材料株は安値引けが続きやすい)。
- 定義:
  ```python
  lower_shadow = (np.minimum(o, c) - l) / rng
  sig = (clv >= q) & (lower_shadow >= s) & ((h - l) >= r * atr.shift(1))
  # 簡易版: sig = clv >= q
  ```
- パラメータ: q ∈ {0.5, 0.6, 0.7}、s ∈ {0.4, 0.5, 0.6}、r ∈ {0, 1.0, 1.5}
- 待機 N: t0 当日を含める(D0=0)で 3〜7。下ヒゲは t0 当日に出ることが多い。
- 根拠: ハンマー(たくり線)の定番。Bulkowski の統計ではハンマーの反転率は約 60%(TrendSpider による引用 https://trendspider.com/blog/what-is-a-hammer/ )。CLV は Chaikin の A/D 線の構成要素。
- 副作用: t0 当日に成立する場合は基準ルールとほぼ同じタイミングで買うため、弱点1の改善幅は A1 より小さいかもしれない。q=0.5 程度なら回数減は 3〜5 割程度と予想。

## A8. セリング・クライマックス(出来高急増+下ヒゲ/引け戻し)

- 狙い: 出来高が平常の数倍に急増した日に引けが戻す=投げ売りの最終局面(在庫一掃)。投げが出切らずに下げ続ける銘柄を避ける。**【弱点1】**。
- 定義:
  ```python
  vr = v / v.rolling(20).mean().shift(1)       # 当日を含めない平均
  climax = (vr >= m) & (clv >= q)
  sig = climax
  # 変形(クライマックス翌日以降の確認): climax 日の安値を割らずに c > h_climax
  ```
- パラメータ: m ∈ {2, 3, 4}、q ∈ {0.4, 0.5, 0.6}
- 待機 N: 3〜7(D0=0 を含める)
- 根拠: 出来高を伴う大きな下落後の反発は古典的な経験則(ワイコフ理論の Selling Climax)。学術的には「大商い後の負け組の反転」と出来高の関係は文献間で結論が割れる(TSE で低出来高の負け組の反転が強いという報告もあり、"Overreaction effects independent of risk and characteristics: evidence from the Japanese stock market" https://ideas.repec.org/a/eee/japwor/v17y2005i4p431-455.html 等)。=逆方向の効果もありうるので、**出来高小(vr<1)版も対照として検証すべき**。
- 副作用: 決算発表日も出来高急増するため、悪材料株(【弱点2】)をむしろ拾う危険あり。A12 との併用が前提に近い。回数は 3〜5 割。

## A9. ギャップダウン後の陽線(寄り底)/ アウトサイド・リバーサル

- 狙い: 寄りで投げ(窓開け下落)が出た後、日中に買い戻される=寄り底。前日安値を割ってから前日終値を超えて引ける「アウトサイド・リバーサル」も同系統。**【弱点1】**。
- 定義:
  ```python
  gap_bull = (o <= c.shift(1) * (1 - g)) & (c >= o * (1 + x))
  outside_rev = (l < l.shift(1)) & (c > c.shift(1)) & (c > o)
  sig = gap_bull | outside_rev     # どちらか単独でも検証
  ```
- パラメータ: g ∈ {0.01, 0.02, 0.03}、x ∈ {0.01, 0.02, 0.03}
- 待機 N: 3〜7(D0=0 含む)
- 根拠: 「窓開け寄り底」は経験則。学術的には TSE で「日中リターンは翌週に反転するが、夜間(ギャップ)リターンは反転しない」という報告があり(Japanese 市場の intraday/overnight reversal 研究、例 https://ideas.repec.org/a/wsi/qjfxxx/v09y2019i01ns2010139219500022.html )、**ギャップで下げた分は戻りにくい**示唆がある。つまり「ギャップ下落後に日中で戻した」は反転確認として意味があるが、ギャップ自体を買う根拠にはならない。
- 副作用: 頻度は低い(イベントの 2〜4 割程度)。

## A10. 連続下落の終了(連続陰線・連続安値引けの後の初陽線)

- 狙い: k 日以上連続で終値が下げた後、初めて前日比プラスで引けた日。連続下落は短期的な売り疲れを示し、その終了を待つ。**【弱点1】**。
- 定義:
  ```python
  dn = (c < c.shift(1)).astype(int)
  streak = dn.groupby((dn == 0).cumsum()).cumsum()       # 連続下落日数
  sig = (streak.shift(1) >= k) & (c > c.shift(1)) & (c > o)
  ```
- パラメータ: k ∈ {3, 4, 5, 6}、陽線条件の有無
- 待機 N: 5〜10
- 根拠: Connors RSI の構成要素「Streak(連続上昇/下落日数)」(Connors Research "ConnorsRSI Pullbacks Guidebook")。国内では「〇連続陰線の後は反発しやすい」という経験則。
- 副作用: 乖離率-20%到達時点で既に連続下落中のことが多く、比較的よく成立する(回数減は 2〜4 割程度)。条件が緩いぶん効果も小さい可能性。

## A11. 市場全体の状態(TOPIX=1306 による地合い判定)

- 狙い: 業種乖離率の代替。「個別だけが下げた」のではなく「市場ごと崩れた中で下げた」場合に限る(**【弱点2】**)、あるいは「市場が反発した日」に買う(**【弱点1】**)。業種乖離率-10%で PF が 1.15→1.70 になった事実から、市場要因の下げに限定するアプローチは有望。
- 定義:
  ```python
  tdev = tp / tp.rolling(25).mean() - 1
  # (a) 地合い悪化フィルタ: 待機期間中のどこかで TOPIX も売られすぎ
  sig_a = tdev.rolling(N).min() <= -t1             # t1 = 0.03〜0.08
  # (b) 相対下落(個別要因の小ささ): 個別乖離のうち市場で説明できる割合
  rel = dev - beta * tdev                           # beta は 1 固定 or 過去250日回帰で推定(shift(1))
  sig_b = rel >= -r1                                # r1 = 0.15〜0.20
  # (c) 市場の反発日: TOPIX が前日高値を終値で上抜け
  sig_c = tp > tp_high.shift(1)                     # 1306 の High を使用
  sig = sig_a & (A1 等の個別確認)                   # 組み合わせ推奨
  ```
- パラメータ: t1 ∈ {0.03, 0.05, 0.08}、r1 ∈ {0.10, 0.15}、beta ∈ {1, 推定値}
- 待機 N: (a)(b) は t0 当日判定(D0=0)でよい。(c) は 3〜7。
- 根拠: 業種乖離率での改善(ブリーフの既存結果)。Chan (2003) "Stock price reaction to news and no-news: drift and reversal after headlines", JFE 70(2) https://econpapers.repec.org/RePEc:eee:jfinec:v:70:y:2003:i:2:p:223-260 —— ニュースのない大きな値動きは反転し、悪材料ニュースを伴う下落はドリフト(下げ継続)する。市場全体の下げは「個別ニュースなし」の代理になる。
- 副作用: (a) は回数が大きく減る(地合い急落は年に数回、取引回数 2〜4 割程度に)。平穏期の取引がほぼゼロになるため、資金稼働率が落ちる。(b) は業種乖離に近い効果を期待でき、回数減は中程度。

## A12. 下落の質フィルタ(決算ギャップ型の急落を除外/段階的下落を優先)

- 狙い: 乖離率-20%への到達が「1日の巨大ギャップダウン(決算・業績下方修正・不祥事)」によるものか、「数日〜数週間かけた下げ」かを価格・出来高だけで判別する。前者は悪材料の織り込みが続きドリフトしやすい(**【弱点2】**)。
- 定義:
  ```python
  ret = c.pct_change()
  gap = o / c.shift(1) - 1
  big_shock = (gap.rolling(L).min() <= -g1) | (ret.rolling(L).min() <= -r1)   # 直近 L 日に単日ショック
  vol_shock = (v / v.rolling(60).mean().shift(1)).rolling(L).max() >= m1
  # 下落のうち夜間(ギャップ)分の比率
  on_share = np.log(o / c.shift(1)).rolling(L).sum() / np.log(c / c.shift(L))
  sig = ~big_shock                     # または on_share < s1
  ```
- パラメータ: L ∈ {5, 10, 25}、g1 ∈ {0.07, 0.10, 0.15}、r1 ∈ {0.10, 0.15}、m1 ∈ {5, 10}、s1 ∈ {0.5, 0.7}
- 待機 N: t0 当日判定(フィルタとして他案と AND)。
- 根拠: Chan (2003)(上記、ニュースあり下落はドリフト・ニュースなしは反転)。TSE における「日中リターンは反転、夜間リターンは反転しない」という報告(A9 の URL)。決算発表は東証では引け後(15:00〜)が多く、ショックは翌日のギャップに出るので、ギャップ比率は決算ショックの良い代理になる(経験則)。
- 副作用: 回数は 2〜4 割減程度と予想。ただし「決算ショックで売られすぎた好業績株の反発」も一部捨てる。逆方向(ショック型のみ買う)も対照として検証して、本当にショック型が悪いかを確認すべき。

---

## 別枠: 外部データが必要な案(参考)

| 案 | 狙い | 入手性・過去データ |
|---|---|---|
| E1. 決算発表日フィルタ(t0 の前 L 日以内に決算発表があれば除外/待機延長) | 【弱点2】A12 の正解版 | J-Quants API(JPX 公式、有料プランで決算発表日・決算短信の過去データあり。無料プランは遅延・期間制限)。TDnet の過去開示は公式には直近 1 か月程度のみ |
| E2. 信用買い残の急増・信用倍率 | 追証投げ一巡(買い残減少)を確認、または買い残の多い銘柄を避ける | JPX 週次(銘柄別信用取引週末残高)。J-Quants でも過去分取得可。週次なので先読みに注意(公表は翌週第2営業日) |
| E3. 空売り比率(市場全体)・個別の空売り残高報告 | 市場の空売り比率 40% 超=売られすぎ(地合い)。個別は踏み上げ余地 | 業種別空売り比率は JPX 日次で 2008 年以降公開。個別の空売り残高(0.5%以上)は JPX 日次公表、過去分は J-Quants 等 |
| E4. 騰落レシオ(25日)/ 新安値銘柄数 | 地合いの売られすぎ(70% 以下等) | 実はキャッシュ済みの全銘柄 OHLCV から**自前計算可能**(ただし上場廃止銘柄が入らず生存者バイアスあり)。外部では nikkei225jp.com 等に長期データ |
| E5. 日経VI | 恐怖指数急騰からのピークアウト | 日経の指数サイトでヒストリカル取得可(2010 年以降あり) |

---

## 上位4案(提案者の推奨)

1. **A1 前日高値更新(k=1、N=7 前後)**
   基準の最大の弱点「急落初日に買って下げ続ける」(11-05 vs 11-06 の事例)に一番素直に効く。定義が1行・パラメータがほぼ無く過学習しにくい。損切り -10% ぎりぎりの取引(最大含み損中央値 -9.6%)が多いという事実から、エントリーを数%遅らせて「最後の下げ」を避けるだけで損切り率が大きく下がる可能性がある。

2. **A11 TOPIX 状態((b) 相対乖離 または (a) TOPIX 乖離率)**
   禁止された業種乖離率で PF が大きく改善した(1.15→1.70)のは「市場/業種要因の下げに限定」したためと考えられ、許可されているデータで最もそれに近いのが TOPIX。Chan (2003) の「ニュースなしの下げは反転、ニュースありはドリフト」とも整合。A1 と AND で組み合わせると両弱点に同時に効く。

3. **A12 下落の質フィルタ(単日ギャップ/単日ショックの除外)**
   「平穏な相場で個別に -20% 下げた銘柄は PF≈1」という既知の分析結果に対し、決算ショック型の下げを価格だけで除く。TSE の「夜間リターンは反転しない」研究とも合う。A11 が市場側から、A12 が個別側から【弱点2】を攻める補完関係。

4. **A2 乖離率の底打ち改善(dev − dev_min ≥ 0.04 前後)**
   A1 と同じく【弱点1】狙いだが、単日の足の形ではなく連続量で下げ止まりを測るので、ノイズ(1日だけの陽線)に強くパラメータ感度を滑らかに調べやすい。A1 が不発(取りこぼしが多すぎる等)だった場合の第一代替。

推奨する検証順: A1 単体 → A11(b) 単体 → A12 単体 → A1×A11、A1×A12 の組み合わせ → A2 で A1 の代替を確認。各案とも資金制約あり/なしの両方で PF・取引回数・最大連敗を比較する。

## 出典
- StockCharts ChartSchool "RSI(2)": https://chartschool.stockcharts.com/table-of-contents/trading-strategies-and-models/trading-strategies/rsi-2
- Connors Research "ConnorsRSI Pullbacks Guidebook": https://c.mql5.com/forextsd/forum/119/connorsrsi-pullbacks-guidebook.pdf
- Chan, W. S. (2003) "Stock price reaction to news and no-news: drift and reversal after headlines", JFE 70(2): https://econpapers.repec.org/RePEc:eee:jfinec:v:70:y:2003:i:2:p:223-260
- "Return reversals in the Tokyo Stock Exchange: A test of stock market overreaction" (J. Japanese & Int'l Economies, 1997): https://ideas.repec.org/a/eee/japwor/v9y1997i3p363-384.html
- "Overreaction effects independent of risk and characteristics: evidence from the Japanese stock market" (2005): https://ideas.repec.org/a/eee/japwor/v17y2005i4p431-455.html
- 日本市場の日中/夜間リターンの反転に関する研究: https://ideas.repec.org/a/wsi/qjfxxx/v09y2019i01ns2010139219500022.html
- Bulkowski, The Pattern Site: https://www.thepatternsite.com/CandleReverse.html
- TrendSpider "What is a Hammer"(Bulkowski のハンマー反転率 約60% の引用): https://trendspider.com/blog/what-is-a-hammer/
- 注: 取引回数の減少度合いはすべて推定(未検証)。出典がない箇所は経験則。
