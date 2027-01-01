"""Download DCS weekly retail price reports and extract selected kg-based items."""
import argparse
import calendar
import re
import time
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import pdfplumber
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
OUT = ROOT / 'data' / 'processed'
SITE = 'https://www.statistics.gov.lk/'
ARCHIVE = urljoin(SITE, 'InflationAndPrices/StaticalInformation/RetailPrices')
PDF_BASE = urljoin(SITE, 'Resource/en/InflationAndPrices/retail/')
ITEMS = {
    'carrot': 'Carrot', 'beansgreen': 'Green Beans', 'brinjal': 'Brinjal',
    'redpumpkin': 'Red Pumpkin', 'beetroot': 'Beetroot',
    'tomatoeno1': 'Tomato No. 1', 'tomatono1': 'Tomato No. 1',
    'cabbaggeseed': 'Cabbage Seed', 'cabbageseed': 'Cabbage Seed',
    'snakegourd': 'Snake Gourd', 'cucumber': 'Cucumber',
    'bitterguard': 'Bitter Gourd', 'bittergourd': 'Bitter Gourd',
    'bandakka': 'Okra', 'leeks': 'Leeks', 'longbeans': 'Long Beans',
    'capsicum': 'Capsicum', 'greenchillies': 'Green Chillies',
}
EXPECTED = sorted(set(ITEMS.values()))
NUM = r'\d[\d,]*\.\d{2}'
PRICE = rf'(?:{NUM}|n\.?\s*a\.?|[-–—])'
PCT = r'(?:[+−-]?\d+(?:\.\d+)?\s*%)'
# Require all three price positions and both comparison/range fields.
# Uncertain rows are logged, rather than shifting a value into the wrong column.
ROW = re.compile(rf'^\s*(?P<item>.+?)\s+1\s*kg\.?\s+(?P<yearago>{PRICE})\s+(?P<previous>{PRICE})\s+(?P<current>{NUM})\s+{PCT}\s+{PCT}\s+(?P<minimum>{NUM})\s+(?P<maximum>{NUM})\s*$', re.I)
LABEL = re.compile(r'^\s*(.+?)\s+1\s*kg\.?\b', re.I)


def normalize(text):
    return re.sub(r'[^a-z0-9]', '', text.lower())


def number(text):
    return float(text.replace(',', ''))


def parse_lines(lines):
    rows, issues = {}, []
    for line in lines:
        label = LABEL.match(line)
        if not label:
            continue
        vegetable = ITEMS.get(normalize(label.group(1)))
        if not vegetable:
            continue
        match = ROW.fullmatch(line)
        if not match:
            issues.append((vegetable, 'Incomplete or unexpected row: ' + line))
            continue
        price = number(match['current'])
        low, high = number(match['minimum']), number(match['maximum'])
        if not (0 < low <= price <= high):
            issues.append((vegetable, 'Price outside reported range: ' + line))
            continue
        if vegetable in rows:
            issues.append((vegetable, 'Duplicate source row: ' + line))
            continue
        rows[vegetable] = (price, match['item'].strip())
    for vegetable in EXPECTED:
        if vegetable not in rows and not any(x[0] == vegetable for x in issues):
            issues.append((vegetable, 'Item not found'))
    return rows, issues


def session():
    s = requests.Session()
    s.headers['User-Agent'] = 'AgriPriceLK academic project (weekly public reports)'
    s.mount('https://', HTTPAdapter(max_retries=Retry(total=2, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=['GET'])))
    return s


def download(s, year, month, week):
    stem = f'DCSB-WRP-{year}-{month:02d}-W{week}'
    target = RAW / (stem + '.pdf')
    url = PDF_BASE + target.name
    if target.exists() and target.read_bytes().startswith(b'%PDF'):
        # Preserve the actual original URL if a wrapper provided a different one.
        sidecar = target.with_suffix('.url')
        return target, sidecar.read_text().strip() if sidecar.exists() else url
    response = s.get(url, timeout=30)
    if not response.content.startswith(b'%PDF'):
        wrapper = urljoin(SITE, 'InflationAndPrices/StaticalInformation/retail/' + stem)
        page = s.get(wrapper, timeout=30)
        page.raise_for_status()
        iframe = BeautifulSoup(page.text, 'html.parser').find('iframe', src=True)
        if not iframe:
            raise ValueError('No PDF or iframe found')
        url = urljoin(page.url, iframe['src'])
        response = s.get(url, timeout=30)
    response.raise_for_status()
    if not response.content.startswith(b'%PDF'):
        raise ValueError('Response is not a PDF')
    target.write_bytes(response.content)
    target.with_suffix('.url').write_text(response.url)
    time.sleep(0.5)
    return target, response.url


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start-year', type=int, default=2024)
    p.add_argument('--end-year', type=int, default=2026)
    p.add_argument('--sample', action='store_true', help='Collect January 2024, week 1 only; writes sample files')
    args = p.parse_args()
    if args.start_year > args.end_year:
        p.error('Start year must not exceed end year')
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    periods = [(2024, 1, 1)] if args.sample else [(y,m,w) for y in range(args.start_year, args.end_year+1) for m in range(1,13) for w in range(1,5)]
    records, errors = [], []
    s = session()
    for year, month, week in periods:
        period = f'{year}-{month:02d}-W{week}'
        url = PDF_BASE + f'DCSB-WRP-{year}-{month:02d}-W{week}.pdf'
        print('Processing', period, flush=True)
        try:
            path, url = download(s, year, month, week)
            with pdfplumber.open(path) as pdf:
                text = pdf.pages[0].extract_text() or ''
            if not re.search(rf'\b{week}(?:st|nd|rd|th)\s+Week\s+of\s+{calendar.month_name[month]}\s+{year}\b', text, re.I):
                raise ValueError('Report title does not match the requested period')
            values, issues = parse_lines(text.splitlines())
            for vegetable, (price, original) in values.items():
                records.append(dict(period=period, year=year, month=month, week_of_month=week, period_id=year*48+(month-1)*4+week-1, vegetable=vegetable, source_item=original, price_lkr_per_kg=price, source_url=url))
            for vegetable, reason in issues:
                errors.append(dict(period=period, vegetable=vegetable, reason=reason, source_url=url))
        except Exception as e:
            errors.append(dict(period=period, vegetable='', reason=f'{type(e).__name__}: {e}', source_url=url))
            print('  Failed:', e, flush=True)
    cols = ['period','year','month','week_of_month','period_id','vegetable','source_item','price_lkr_per_kg','source_url']
    data = pd.DataFrame(records, columns=cols).sort_values(['period_id','vegetable'])
    prefix = 'sample_' if args.sample else ''
    data.to_csv(OUT / f'{prefix}vegetable_prices.csv', index=False)
    pd.DataFrame(errors, columns=['period','vegetable','reason','source_url']).to_csv(OUT / f'{prefix}collection_issues.csv', index=False)
    print(f'Collected {len(data)} of {len(periods)*len(EXPECTED)} potential observations; {data.period.nunique()} report periods represented; {len(errors)} logged issues.')
    if data.empty:
        raise SystemExit('No records extracted. Inspect issues and source PDFs before continuing.')
    print(data.groupby('vegetable').size().to_string())


if __name__ == '__main__':
    main()
