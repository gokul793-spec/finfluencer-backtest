import pandas as pd

from src import data_loader as dl


def test_old_format_parser():
    df = pd.DataFrame({
        "INSTRUMENT": ["FUTIDX", "OPTIDX", "OPTIDX", "FUTSTK"],
        "SYMBOL": ["NIFTY", "NIFTY", "BANKNIFTY", "RELIANCE"],
        "EXPIRY_DT": ["31-JAN-2019"] * 4, "STRIKE_PR": [0, 10800, 26000, 0],
        "OPTION_TYP": ["XX", "CE", "CE", "XX"],
        "OPEN": [10900, 120, 50, 1], "HIGH": [11000, 130, 60, 1], "LOW": [10800, 100, 40, 1],
        "CLOSE": [10950, 125, 55, 1], "SETTLE_PR": [10950, 125, 55, 1],
        "OPEN_INT": [100, 200, 300, 400], "TIMESTAMP": ["01-JAN-2019"] * 4})
    fut, opt = dl.parse_any_fo(df)
    assert len(fut) == 1 and len(opt) == 1                       # only NIFTY index rows survive
    assert opt.iloc[0]["strike"] == 10800 and opt.iloc[0]["opt_type"] == "CE"
    assert fut.iloc[0]["expiry"] == pd.Timestamp("2019-01-31")


def test_udiff_parser():
    df = pd.DataFrame({
        "TradDt": ["2024-08-01"] * 3, "TckrSymb": ["NIFTY", "NIFTY", "FINNIFTY"],
        "FinInstrmTp": ["IDF", "IDO", "IDO"], "XpryDt": ["2024-08-29"] * 3,
        "StrkPric": [None, 24500, 23000], "OptnTp": [None, "PE", "PE"],
        "OpnPric": [24800, 90, 10], "HghPric": [24900, 95, 11], "LwPric": [24700, 80, 9],
        "ClsPric": [24850, 85, 10], "SttlmPric": [24850, 85, 10], "OpnIntrst": [1, 2, 3]})
    fut, opt = dl.parse_any_fo(df)
    assert len(fut) == 1 and len(opt) == 1
    assert opt.iloc[0]["opt_type"] == "PE" and opt.iloc[0]["strike"] == 24500
    assert fut.iloc[0]["date"] == pd.Timestamp("2024-08-01")


def test_expiry_weekday_change_is_data_driven(tmp_path):
    from src.synthetic import make_synthetic
    make_synthetic(tmp_path, start="2025-07-01", end="2025-10-31")
    _, _, opt = dl.load_processed(tmp_path)
    wd = pd.Series(sorted(opt["expiry"].unique())).dt.weekday
    assert {1, 3} <= set(wd)                                      # Tuesday AND Thursday both present
