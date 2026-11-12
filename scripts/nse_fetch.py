"""Download NSE public archive files for accuracy-v2 features (phase 3) and
keep only what the 58-stock universe needs. Resumable and polite (one request
at a time, a delay between requests, retries with back-off).

    python scripts/nse_fetch.py mto   # delivery % per stock      (2011 on)
    python scripts/nse_fetch.py fo    # F&O bhavcopy -> per stock OI, PCR (old format to 2024-07-05, UDiFF after)
    python scripts/nse_fetch.py part  # participant-wise OI: FII / DII / client index-futures positioning (2012 on)
    python scripts/nse_fetch.py build # merge the daily parts into SENSEI_HOME/data/nse_features.parquet

Daily parsed rows go to SENSEI_HOME/raw/nse/<kind>/<YYYYMMDD>.parquet (or a
.missing marker for a 404, e.g. a holiday). Raw files are not kept.
Data for date t is published after the close of t, so features built from it
are used for signals dated t (the signal is formed after the close) and the
v2 pipeline enters at the next open at the earliest.
"""

from __future__ import annotations

import io
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import requests  # noqa: E402

from src.data.nifty50 import backtest_universe  # noqa: E402
from src.utils import paths  # noqa: E402

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept": "*/*"}
DELAY = 0.35
START = {"mto": "2011-01-01", "fo": "2016-01-01", "part": "2012-01-01"}  # older F&O files return 403
UDIFF_FROM = pd.Timestamp("2024-07-08")
# NSE symbol history for renamed stocks: current ticker -> older NSE symbols
ALIASES = {"ETERNAL": ["ZOMATO"], "LTM": ["LTIM", "LTI"], "TMPV": ["TATAMOTORS"], "JIOFIN": [], "INDIGO": []}


def symbols() -> dict[str, str]:
    """NSE symbol -> our ticker."""
    out = {}
    for t in backtest_universe():
        s = t.removesuffix(".NS")
        out[s] = t
        for a in ALIASES.get(s, []):
            out.setdefault(a, t)
    return out


def raw_dir(kind: str) -> Path:
    d = paths.home() / "raw" / "nse" / kind
    d.mkdir(parents=True, exist_ok=True)
    return d


def trading_days(kind: str) -> list[pd.Timestamp]:
    p = pd.read_parquet(paths.prices_parquet(), columns=["ticker", "date"])
    days = sorted(p.loc[p["ticker"] == "^NSEI", "date"].unique())
    return [pd.Timestamp(d) for d in days if pd.Timestamp(d) >= pd.Timestamp(START[kind])]


def get(session: requests.Session, url: str) -> bytes | None:
    for attempt in range(4):
        try:
            r = session.get(url, headers=UA, timeout=40)
        except requests.RequestException:
            time.sleep(3 * (attempt + 1))
            continue
        if r.status_code == 200:
            return r.content
        if r.status_code == 404 or (r.status_code == 403 and attempt == 3):
            return None  # 403 that persists: the archive withholds that file; treat it as missing
        time.sleep(5 * (attempt + 1))  # 403 / 5xx: back off
    raise RuntimeError(f"failed after retries: {url}")


def url_for(kind: str, d: pd.Timestamp) -> str:
    if kind == "mto":
        return f"https://archives.nseindia.com/archives/equities/mto/MTO_{d:%d%m%Y}.DAT"
    if kind == "part":
        return f"https://archives.nseindia.com/content/nsccl/fao_participant_oi_{d:%d%m%Y}.csv"
    if d >= UDIFF_FROM:
        return f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    mon = d.strftime("%b").upper()
    return f"https://archives.nseindia.com/content/historical/DERIVATIVES/{d:%Y}/{mon}/fo{d:%d}{mon}{d:%Y}bhav.csv.zip"


def parse_mto(b: bytes, d: pd.Timestamp, sym: dict) -> pd.DataFrame:
    rows = []
    for line in b.decode("latin-1").splitlines():
        f = line.split(",")
        if len(f) >= 7 and f[0].strip() == "20" and f[3].strip() == "EQ" and f[2].strip() in sym:
            try:
                rows.append((sym[f[2].strip()], float(f[4]), float(f[5]), float(f[6])))
            except ValueError:
                pass
    df = pd.DataFrame(rows, columns=["ticker", "traded_qty", "deliv_qty", "deliv_pct"])
    df["date"] = d
    return df


def parse_fo(b: bytes, d: pd.Timestamp, sym: dict) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        raw = pd.read_csv(z.open(z.namelist()[0]))
    if d >= UDIFF_FROM:
        raw = raw.rename(columns={"TckrSymb": "SYMBOL", "FinInstrmTp": "INSTRUMENT", "OptnTp": "OPTION_TYP",
                                  "OpnIntrst": "OPEN_INT", "ChngInOpnIntrst": "CHG_IN_OI"})
        raw["INSTRUMENT"] = raw["INSTRUMENT"].map({"STF": "FUTSTK", "STO": "OPTSTK", "IDF": "FUTIDX",
                                                   "IDO": "OPTIDX"}).fillna(raw["INSTRUMENT"])
    raw["SYMBOL"] = raw["SYMBOL"].astype(str).str.strip()
    raw = raw[raw["SYMBOL"].isin(sym)]
    fut = raw[raw["INSTRUMENT"] == "FUTSTK"].groupby("SYMBOL")[["OPEN_INT", "CHG_IN_OI"]].sum()
    opt = raw[raw["INSTRUMENT"] == "OPTSTK"]
    ce = opt[opt["OPTION_TYP"].astype(str).str.strip() == "CE"].groupby("SYMBOL")["OPEN_INT"].sum()
    pe = opt[opt["OPTION_TYP"].astype(str).str.strip() == "PE"].groupby("SYMBOL")["OPEN_INT"].sum()
    df = pd.DataFrame({"fut_oi": fut["OPEN_INT"], "fut_oi_chg": fut["CHG_IN_OI"], "call_oi": ce, "put_oi": pe})
    df.index = df.index.map(sym)
    df = df.groupby(level=0).sum(min_count=1).reset_index(names="ticker")
    df["date"] = d
    return df


def parse_part(b: bytes, d: pd.Timestamp, sym: dict) -> pd.DataFrame:
    txt = b.decode("latin-1").splitlines()
    i = next(n for n, line in enumerate(txt) if line.lower().startswith("client type"))
    df = pd.read_csv(io.StringIO("\n".join(txt[i:])))
    df.columns = [c.strip() for c in df.columns]
    df["Client Type"] = df["Client Type"].astype(str).str.strip()
    out = {"date": d}
    for who in ("FII", "DII", "Client", "Pro"):
        r = df[df["Client Type"] == who]
        if r.empty:
            continue
        r = r.iloc[0]
        L, S = float(r["Future Index Long"]), float(r["Future Index Short"])
        out[f"{who.lower()}_idxfut_long_share"] = L / (L + S) if L + S else None
    return pd.DataFrame([out])


PARSERS = {"mto": parse_mto, "fo": parse_fo, "part": parse_part}


def fetch(kind: str) -> None:
    sym = symbols()
    out = raw_dir(kind)
    days = trading_days(kind)
    s = requests.Session()
    done = n_new = 0
    t0 = time.time()
    for d in days:
        f, miss = out / f"{d:%Y%m%d}.parquet", out / f"{d:%Y%m%d}.missing"
        if f.exists() or miss.exists():
            done += 1
            continue
        b = get(s, url_for(kind, d))
        if b is None:
            miss.touch()
        else:
            try:
                PARSERS[kind](b, d, sym).to_parquet(f, index=False)
            except Exception as e:  # noqa: BLE001 - one bad file must not stop the run
                (out / f"{d:%Y%m%d}.error").write_text(repr(e))
        n_new += 1
        if n_new % 100 == 0:
            print(f"{kind}: {done + n_new}/{len(days)} days ({time.time() - t0:.0f}s)", flush=True)
        time.sleep(DELAY)
    print(f"{kind}: done, {len(list(out.glob('*.parquet')))} days parsed, {len(list(out.glob('*.missing')))} missing, "
          f"{len(list(out.glob('*.error')))} errors")


def build() -> None:
    parts = {}
    for kind in PARSERS:
        files = sorted(raw_dir(kind).glob("*.parquet"))
        parts[kind] = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame()
        print(kind, parts[kind].shape)
    out = paths.data_dir() / "nse_features.parquet"
    stock = parts["mto"]
    if not parts["fo"].empty:
        stock = stock.merge(parts["fo"], on=["ticker", "date"], how="outer") if not stock.empty else parts["fo"]
    stock.to_parquet(out, index=False)
    if not parts["part"].empty:
        parts["part"].to_parquet(paths.data_dir() / "nse_participants.parquet", index=False)
    print("wrote", out)


if __name__ == "__main__":
    k = sys.argv[1]
    build() if k == "build" else fetch(k)
