import pandas as pd
import requests
from io import BytesIO
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

PAGE_URL = (
    "https://www.jpx.co.jp/markets/"
    "statistics-equities/misc/01.html"
)

class ExcelLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        href = dict(attrs).get("href", "")
        if urlparse(href).path.lower().endswith(
            (".xls", ".xlsx")
        ):
            self.links.append(urljoin(PAGE_URL, href))

session = requests.Session()
session.headers.update({
    "User-Agent": "Mozilla/5.0"
})

page = session.get(PAGE_URL, timeout=60)
page.raise_for_status()

parser = ExcelLinks()
parser.feed(page.text)

print("Excel links:", parser.links)

if not parser.links:
    raise RuntimeError("No Excel link found")

markets = [
    "プライム（内国株式）",
    "スタンダード（内国株式）",
    "グロース（内国株式）"
]

df = None

for url in parser.links:
    try:
        print("Downloading:", url)
        response = session.get(url, timeout=60)
        response.raise_for_status()

        candidate = pd.read_excel(
            BytesIO(response.content),
            dtype={"コード": str}
        )

        required = {
            "コード", "銘柄名",
            "市場・商品区分", "33業種区分"
        }

        if required.issubset(candidate.columns):
            df = candidate
            break

    except Exception as e:
        print("Download error:", e)

if df is None:
    raise RuntimeError("Valid stock list not found")

df = df[
    df["市場・商品区分"].isin(markets)
].copy()

if df.empty:
    raise RuntimeError("No listed stocks found")

df = df.rename(columns={
    "コード": "code",
    "銘柄名": "name",
    "市場・商品区分": "market",
    "33業種区分": "sector"
})

df["code"] = df["code"].str.strip()
df["ticker"] = df["code"] + ".T"

df = df[
    ["code", "ticker", "name", "market", "sector"]
].drop_duplicates("code")

df.to_csv(
    "jpx_stocks.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Total stocks:", len(df))
print("\nMarket counts:")
print(df["market"].value_counts())
print("\nSample:")
print(df.head(10).to_string(index=False))
