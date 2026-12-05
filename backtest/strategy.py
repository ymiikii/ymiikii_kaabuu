"""売買ロジック(ストラテジー)の基底クラス

自作ロジックは Strategy を継承し、signals() を実装するだけで動きます。
エンジンは「当日終値でシグナル判定 → 翌営業日の始値で約定」で動くため、
signals() の中では当日までのデータだけを使う限り先読み(未来の情報)は起きません。
(shift(-1) など未来方向のずらしは使わないこと)
"""
from __future__ import annotations

import pandas as pd


class Strategy:
    """ストラテジーの基底クラス

    クラス属性 `params` に既定パラメータを書いておくと、
    コマンドラインの `--param 名前=値` で上書きできます (self.p.名前 で参照)。

    リスク管理(エンジン側で日中の値動きを使って判定):
      stop_loss     : 買値からの損切り幅(0.08 = -8%)。None で無効
      take_profit   : 買値からの利確幅(0.25 = +25%)。None で無効
      trailing_stop : 保有中の最高値からの下落幅(0.15 = -15%)。None で無効
      max_hold_days : 最大保有営業日数。None で無効
    これらも params に同名で書けば --param で変更できます。
    """

    name = "base"
    params: dict = {}

    # リスク管理の既定値(params に同名キーがあればそちらが優先)
    stop_loss = None
    take_profit = None
    trailing_stop = None
    max_hold_days = None

    def __init__(self, **overrides):
        merged = dict(self.params)
        for k, v in overrides.items():
            if k not in merged and not hasattr(type(self), k):
                raise ValueError(f"未知のパラメータ: {k} (使えるもの: {sorted(merged)})")
            merged[k] = _cast(v, merged.get(k, getattr(type(self), k, None)))
        self.p = _Params(merged)
        for k in ("stop_loss", "take_profit", "trailing_stop", "max_hold_days"):
            if k in merged:
                setattr(self, k, merged[k])

    # ---- 実装するメソッド ----
    def signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """1銘柄分の日足 (列: Open, High, Low, Close, Volume / 日付昇順) を受け取り、
        同じ index で次の列を持つ DataFrame を返す。

          entry : bool  その日の終値時点で買いシグナル(翌営業日の寄りで買う)
          exit  : bool  その日の終値時点で売りシグナル(翌営業日の寄りで売る)
          score : float (任意) 同じ日に買い候補が複数あるときの優先度。大きいほど優先
        """
        raise NotImplementedError

    def describe(self) -> str:
        risk = {k: getattr(self, k) for k in
                ("stop_loss", "take_profit", "trailing_stop", "max_hold_days")}
        return f"{self.name} params={dict(self.p)} risk={risk}"


class _Params(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e


def _cast(v, ref):
    """コマンドライン由来の文字列を既定値の型に合わせて変換"""
    if not isinstance(v, str):
        return v
    if v.lower() in ("none", "null", ""):
        return None
    if isinstance(ref, bool):
        return v.lower() in ("1", "true", "yes", "on")
    if isinstance(ref, int):
        return int(float(v))
    if isinstance(ref, float) or ref is None:
        try:
            f = float(v)
            return int(f) if f.is_integer() and "." not in v and ref is None else f
        except ValueError:
            return v
    return v
