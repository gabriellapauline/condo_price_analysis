# Condo price analysis

Explore Singapore private residential sale prices and test whether a specific unit,
such as a PropertyGuru or 99.co listing, is likely to make money over your holding
period, given your mortgage rate and downpayment.

## What it does

- **Data.** Pulls 5 years of caveated transactions from the URA Data Service API,
  imports URA's CSV export, or loads synthetic demo data for trying the app.
- **Location.** Geocodes an address or project, then lists nearby MRT/LRT stations,
  schools (primary schools separately), supermarkets, malls, hawker centres, parks and
  clinics from OpenStreetMap, with distances.
- **Market charts.** Median psf by quarter and segment, volume, psf by district, and a
  project map.
- **Unit analysis.** Models the whole buy, hold and sell cycle: BSD, ABSD, mortgage
  amortisation, maintenance, property tax, rent, SSD and selling costs. It reports net
  profit, return on cash invested, IRR, breakeven price growth, a 10,000-path Monte Carlo using
  historical volatility, a holding period × growth sensitivity grid, and a comparison
  with recent similar-size sales in the same project.
- **Verdict.** Scores asking price vs comparables, breakeven vs historical growth,
  chance of profit and IRR into Favourable, Marginal or Unfavourable, with reasons.

## Run it

```sh
uv sync
uv run streamlit run app/streamlit_app.py
```

Then load data from the **Data** tab, or from the command line:

```sh
export URA_ACCESS_KEY=...          # free: https://eservice.ura.gov.sg/maps/api/reg.html
uv run condo fetch-ura             # real transactions, replaces the previous URA pull
uv run condo import-csv export.csv # URA website CSV export
uv run condo demo                  # synthetic data, labelled DEMO in the app
uv run condo status
```

Data is stored in `data/` (git-ignored). Set `CONDO_DATA_DIR` to put it elsewhere.
Importing the same CSV file twice does nothing. When URA API data is present, CSV rows
from months the API covers are ignored, because the API is authoritative there.

Geocoding uses OpenStreetMap Nominatim by default. Set `ONEMAP_TOKEN` to use OneMap
instead, which has better coverage of Singapore building names.

## Listings

PropertyGuru blocks automated requests with a Cloudflare challenge and forbids scraping
in its terms, so the app cannot fetch a listing URL. Instead:

1. Open the listing in your browser.
2. Press Cmd+A, then Cmd+C.
3. In **Analyse a unit**, open **Paste a listing**, paste, and click **Fill in from listing**.

The app fills in the asking price, size, current rent (if the unit is tenanted), a 25%
downpayment, and the project when it matches one in your transaction data. It also
shows bedrooms, bathrooms, tenure, year built and district. Check the values before
relying on the result. The parser looks for patterns, not one site's layout, so it
should work on 99.co and similar pages too, but only PropertyGuru has been tested.

## Assumptions to check

Stamp duty rates are in `src/condo/finance.py`: BSD bands from Feb 2023, ABSD from
27 Apr 2023, SSD (16/12/8/4% within 4 years) for purchases from 4 Jul 2025. Verify them
with IRAS before relying on a result. The model treats rent, maintenance and property
tax as flat, and ignores refinancing, vacancy and CPF accrued interest.

The loan cap follows the MAS table for individual borrowers with bank loans: 75%, 45%
and 35% of price for the 1st, 2nd and 3rd or later housing loan, falling to 55%, 25% and
15% when the tenure exceeds 30 years or age plus tenure exceeds 65. The app counts
"this will be your Nth property" as your Nth housing loan, and does not split the
downpayment between CPF and cash beyond reporting the minimum cash required (5% of
price for a first loan at 75%, 10% for a first loan at 55%, 25% for later loans).

## Tests

```sh
uv run pytest
```
