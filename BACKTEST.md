# 日本株バックテスト環境

東証の日足(Yahoo Finance)で売買ロジックを検証するための環境です。
複数銘柄を同時に保有するポートフォリオとして、資金・単元株・手数料・損切りまで含めて計算します。

## セットアップ

```bash
pip install -r requirements.txt
python -m pytest -q tests      # エンジンの動作確認
```

## 使い方

```bash
# 少数銘柄で試す
python run_backtest.py --strategy ma_cross --codes 7203,6758,9984 --start 2018-01-01

# スクリーナーのブレイク条件をプライム市場全体で検証
python run_backtest.py --strategy breakout --universe data_j.xls --market プライム --start 2016-01-01

# パラメータ・資金管理を変える
python run_backtest.py --strategy breakout --universe data_j.xls --market プライム \
    --param stop_loss=0.06 --param lookback=40 --max-positions 5 --position-size 0.2 --commission 0.001
```

```bash
# 25日線乖離率 -35% 割れで買い、-10%損切り/+20%利確。推定時価総額1000億円以上、全シグナルを売買
python run_backtest.py --strategy ma_deviation --universe data_j.xls --start 2010-01-01 \
    --min-cap 1e11 --all-signals --fixed-amount 1e8
```

- `--min-cap`: 買いシグナル日の推定時価総額(= 現在の発行済株式数 × その日の株価)の下限(円)
- `--sector-dev` と `--param sector_threshold=-0.10`: 業種乖離率(同じ33業種の銘柄の25日線乖離率の中央値)が
  -10% 以下のときだけ買う。個別の悪材料による下げを除き、業種全体の下げが進んでから買う
- `--entry-timing`: 買いの約定。`next_open`(翌営業日の寄り・既定)/ `next_close`(翌営業日の引け)/
  `same_close`(シグナル当日の引け)。`same_close` は `--param signal_price=low`(当日安値で乖離率を判定)と組み合わせる想定
- `--all-signals`: 資金・保有数の制約なしで全シグナルを固定金額で売買。ルール自体の勝率・PFを見るとき用
  (この場合、資産推移系の指標は意味を持ちません)

結果は `results/<名前>_<日時>/` に出力されます。

| ファイル | 内容 |
|---|---|
| `report.html` | 資産推移・ドローダウンのグラフ、成績、年別リターン、銘柄別損益、取引一覧 |
| `trades.csv` | 1行=1往復の取引(買値・売値・損益・保有日数・決済理由・保有中の最大含み益/損) |
| `equity.csv` | 日次の現金・評価額・保有銘柄数 |
| `summary.json` | 成績指標 |

GitHub の Actions タブから **Backtest** ワークフローを手動実行することもできます(結果は Artifact としてダウンロード)。

## 自分の売買ロジックを書く

`backtest/strategies/my_strategy.py` をコピーして `signals()` を書き換えます。

```python
class MyStrategy(Strategy):
    name = "my_strategy"
    params = {"fast": 5, "slow": 25, "stop_loss": 0.07, "max_hold_days": 20}

    def signals(self, df):           # df: 1銘柄の Open/High/Low/Close/Volume
        c = df["Close"]
        f, s = c.rolling(self.p.fast).mean(), c.rolling(self.p.slow).mean()
        return pd.DataFrame({
            "entry": (f > s) & (f.shift(1) <= s.shift(1)),   # 買いシグナル
            "exit":  f < s,                                    # 売りシグナル
            "score": c / c.shift(60),                          # 同日に候補が多いときの優先度
        })
```

```bash
python run_backtest.py --strategy my_strategy --codes 7203,6758
python run_backtest.py --strategy path/to/other.py --universe data_j.xls
```

- `params` の値は `--param 名前=値` で上書きできます
- 使えるリスク管理: `stop_loss`(損切り) / `take_profit`(利確) / `trailing_stop`(高値からの下落) / `max_hold_days`(保有期限)

## 約定ルール

| 項目 | 内容 |
|---|---|
| 約定タイミング | 当日終値でシグナル判定 → **翌営業日の始値**で売買(先読み防止) |
| 損切り・利確 | 日中の高値・安値で判定。寄りで逆指値を越えていれば始値で約定。同日に両方届いたら損切り優先 |
| 株数 | 時価評価額 × `--position-size` を上限に、100株単位(`--lot`)。当日出来高の5%まで(`--max-volume-pct`) |
| 同時保有 | `--max-positions` まで。候補が多い日は `score` の高い順 |
| ストップ高/安 | 始値=高値=安値の張り付き日は、上げ張り付きで買えない・下げ張り付きで売れない |
| コスト | 手数料率 `--commission`(既定0)、スリッページ `--slippage`(既定0.1%) |
| ベンチマーク | TOPIX連動ETF(1306)。`--benchmark` で変更可 |

## 注意点

- **生存者バイアス**: `data_j.xls` は現在上場中の銘柄だけなので、過去に上場廃止した銘柄が含まれず成績が良く出やすくなります
- 価格は分割調整済み・配当は含みません
- Yahoo のデータは分割前後の値が数日だけ未調整のことがあるため、前後と桁違いの日は除外・未調整の段差(分割情報が無いものも含む)は分割比率で補正しています(`backtest/data.py` の `repair`)
- 株価は `data_cache/` に保存され、2回目以降は差分だけ取得します(`--refresh` で再取得)
- 自前のCSV(`コード.csv`、列: Date,Open,High,Low,Close,Volume)は `--csv-dir フォルダ` で使えます

## 構成

```
run_backtest.py              コマンドライン
backtest/
  strategy.py                ストラテジーの基底クラス
  engine.py                  ポートフォリオのシミュレーション
  data.py                    価格の取得・キャッシュ・補正
  metrics.py                 成績指標
  report.py                  CSV / HTML 出力
  features.py                業種乖離率など、複数銘柄から作る補助指標
  strategies/
    breakout.py              breakout_screener.py のブレイク条件
    ma_cross.py              移動平均クロス(動作確認用)
    ma_deviation.py          25日線乖離率の逆張り
    my_strategy.py           自作ロジックのテンプレート(RSI押し目買い)
tests/test_engine.py         約定ルールのテスト
```
