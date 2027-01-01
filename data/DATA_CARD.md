# Data card — draft

- Source: Department of Census and Statistics, Sri Lanka, Weekly Retail Prices for selected Consumer Items Colombo District.
- Archive: https://www.statistics.gov.lk/InflationAndPrices/StaticalInformation/RetailPrices
- Intended period: January 2024 to December 2026; actual coverage pending collection.
- Unit of observation: a vegetable in one DCS reporting period (four per month).
- Number of records: pending collection and validation.
- Fields: `period` (source period label), `year`, `month`, `week_of_month`, `period_id` (sequential integer for reporting periods), `vegetable` (normalized label), `source_item` (original label), `price_lkr_per_kg` (current-period average price), `source_url` (PDF provenance).
- Known limitations: Colombo District markets only, retail rather than wholesale prices, missing or unreadable records, no direct weather or supply data, reporting periods not assumed to be seven days. Extraction rejects incomplete rows even if a current price is present.
- Redistribution terms: pending confirmation from DCS. Do not claim an open license until verified.
- Dataset link: pending publication.
