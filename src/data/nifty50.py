# src/data/nifty50.py

"""
NIFTY 50 constituents mapping.

Key:
    Human-readable company name (used in UI)

Value:
    Yahoo Finance ticker symbol

Current as of the September 30, 2026 rebalance (Wipro out, BSE in). Earlier
changes reflected here: Mar 2024 UPL -> Shriram Finance; Sep 2024 Divi's,
LTIMindtree -> Trent, BEL; Mar 2025 BPCL, Britannia -> Jio Financial,
Eternal; Sep 2025 IndusInd, Hero MotoCorp -> InterGlobe, Max Healthcare;
Oct 2025 Tata Motors demerger (the listed entity is now TMPV.NS and keeps
the full Tata Motors price history).

FORMER_CONSTITUENTS are stocks that left the index recently. The backtest
universe includes them to reduce (not remove) survivorship bias.
"""

NIFTY_50 = {
    "Adani Enterprises": "ADANIENT.NS",
    "Adani Ports": "ADANIPORTS.NS",
    "Apollo Hospitals": "APOLLOHOSP.NS",
    "Asian Paints": "ASIANPAINT.NS",
    "Axis Bank": "AXISBANK.NS",
    "Bajaj Auto": "BAJAJ-AUTO.NS",
    "Bajaj Finance": "BAJFINANCE.NS",
    "Bajaj Finserv": "BAJAJFINSV.NS",
    "Bharat Electronics": "BEL.NS",
    "Bharti Airtel": "BHARTIARTL.NS",
    "BSE": "BSE.NS",
    "Cipla": "CIPLA.NS",
    "Coal India": "COALINDIA.NS",
    "Dr Reddy's Labs": "DRREDDY.NS",
    "Eicher Motors": "EICHERMOT.NS",
    "Eternal": "ETERNAL.NS",
    "Grasim": "GRASIM.NS",
    "HCL Technologies": "HCLTECH.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "HDFC Life": "HDFCLIFE.NS",
    "Hindalco": "HINDALCO.NS",
    "Hindustan Unilever": "HINDUNILVR.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "InterGlobe Aviation": "INDIGO.NS",
    "Infosys": "INFY.NS",
    "ITC": "ITC.NS",
    "Jio Financial": "JIOFIN.NS",
    "JSW Steel": "JSWSTEEL.NS",
    "Kotak Mahindra Bank": "KOTAKBANK.NS",
    "Larsen & Toubro": "LT.NS",
    "Mahindra & Mahindra": "M&M.NS",
    "Maruti Suzuki": "MARUTI.NS",
    "Max Healthcare": "MAXHEALTH.NS",
    "Nestle India": "NESTLEIND.NS",
    "NTPC": "NTPC.NS",
    "ONGC": "ONGC.NS",
    "Power Grid": "POWERGRID.NS",
    "Reliance Industries": "RELIANCE.NS",
    "SBI": "SBIN.NS",
    "SBI Life": "SBILIFE.NS",
    "Shriram Finance": "SHRIRAMFIN.NS",
    "Sun Pharma": "SUNPHARMA.NS",
    "Tata Consumer": "TATACONSUM.NS",
    "Tata Motors PV": "TMPV.NS",
    "Tata Steel": "TATASTEEL.NS",
    "TCS": "TCS.NS",
    "Tech Mahindra": "TECHM.NS",
    "Titan": "TITAN.NS",
    "Trent": "TRENT.NS",
    "UltraTech Cement": "ULTRACEMCO.NS",
}

FORMER_CONSTITUENTS = {
    "BPCL": "BPCL.NS",
    "Britannia": "BRITANNIA.NS",
    "Divi's Laboratories": "DIVISLAB.NS",
    "Hero MotoCorp": "HEROMOTOCO.NS",
    "IndusInd Bank": "INDUSINDBK.NS",
    "LTIMindtree": "LTM.NS",
    "UPL": "UPL.NS",
    "Wipro": "WIPRO.NS",
}

INDEX_TICKER = "^NSEI"

SECTORS = {
    "FIN": ["AXISBANK.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS", "BSE.NS", "HDFCBANK.NS",
            "HDFCLIFE.NS", "ICICIBANK.NS", "INDUSINDBK.NS", "JIOFIN.NS", "KOTAKBANK.NS",
            "SBILIFE.NS", "SBIN.NS", "SHRIRAMFIN.NS"],
    "IT": ["HCLTECH.NS", "INFY.NS", "LTM.NS", "TCS.NS", "TECHM.NS", "WIPRO.NS"],
    "AUTO": ["BAJAJ-AUTO.NS", "EICHERMOT.NS", "HEROMOTOCO.NS", "M&M.NS", "MARUTI.NS", "TMPV.NS"],
    "FMCG": ["BRITANNIA.NS", "HINDUNILVR.NS", "ITC.NS", "NESTLEIND.NS", "TATACONSUM.NS"],
    "HEALTH": ["APOLLOHOSP.NS", "CIPLA.NS", "DIVISLAB.NS", "DRREDDY.NS", "MAXHEALTH.NS",
               "SUNPHARMA.NS"],
    "METALS": ["COALINDIA.NS", "HINDALCO.NS", "JSWSTEEL.NS", "TATASTEEL.NS"],
    "ENERGY": ["BPCL.NS", "NTPC.NS", "ONGC.NS", "POWERGRID.NS", "RELIANCE.NS"],
    "MATERIALS": ["ASIANPAINT.NS", "GRASIM.NS", "ULTRACEMCO.NS", "UPL.NS"],
    "INDUSTRIALS": ["ADANIENT.NS", "ADANIPORTS.NS", "BEL.NS", "INDIGO.NS", "LT.NS"],
    "CONSUMER": ["ETERNAL.NS", "TITAN.NS", "TRENT.NS"],
    "TELECOM": ["BHARTIARTL.NS"],
}

TICKER_SECTOR = {t: s for s, ts in SECTORS.items() for t in ts}


def backtest_universe() -> list[str]:
    """Current constituents plus recent leavers, sorted."""
    return sorted(set(NIFTY_50.values()) | set(FORMER_CONSTITUENTS.values()))


# Market-wide series used as features (src/targets/features.py). Stored in
# the same warehouse but never passed through clean_prices (no corporate
# actions; their own calendars). Non-NSE series are used with a one-day lag
# (value dated strictly before the NSE date), see macro_features().
MACRO_TICKERS = {
    "india_vix": "^INDIAVIX",
    "usdinr": "INR=X",
    "brent": "BZ=F",
    "sp500": "^GSPC",
}
