import pandas as pd

from backtest.strategies.ma_deviation_accel import acceleration


def test_acceleration_pattern():
    # -3%, -6%, -10% は加速。-10%, -6%, -3% は減速
    c = pd.Series([100, 97, 97 * 0.94, 97 * 0.94 * 0.90, 100, 90, 90 * 0.94, 90 * 0.94 * 0.97])
    a = acceleration(c, accel=1.5, first=0.01, last=0.05)
    assert list(a) == [False, False, False, True, False, False, False, False]


def test_acceleration_needs_last_drop():
    c = pd.Series([100, 99, 99 * 0.985, 99 * 0.985 * 0.977])   # -1%, -1.5%, -2.3%: 加速だが当日が小さい
    assert not acceleration(c, last=0.05).any()
    assert acceleration(c, last=0.02).iloc[-1]
