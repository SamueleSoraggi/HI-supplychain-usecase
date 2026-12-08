# Supply-chain case: will it arrive in time?

A Human Intelligence use case. A Bayesian analysis of a real multi-stage international supply chain: 6,804 shipments of medicines and test kits from factories in India, Europe, the US and Asia to 43 countries, by air, sea, truck and charter, direct from the factory or through regional distribution centres. It ends in concrete **"what if"** questions a supply-chain manager can act on: when to order, air or sea, which route keeps its promise, and how much safety stock to hold when a disruption hits.

## Data

USAID, *Supply Chain Shipment Pricing Data* (SCMS delivery history, PEPFAR, 2006–2015), [data.usaid.gov/d/a3rc-nmf6](https://data.usaid.gov/d/a3rc-nmf6), published under [CC BY-ND 4.0](https://creativecommons.org/licenses/by-nd/4.0/).

- `data/SCMS_Delivery_History_Dataset.csv`: 10,324 order lines, **unmodified** (as the licence requires for redistribution; all cleaning happens in `analysis.py`). SHA-256 `918b992d…`, checked on every run.
- The USAID site is not reachable from the build machine. The file was taken from public GitHub mirrors: four independent repositories hold byte-identical copies, and two Git LFS mirrors point to the same SHA-256.

## Human knowledge in the model

Set in `PRIOR` at the top of `analysis.py`, meant to be changed by the client:

| Assumption | Value |
|---|---|
| Order-to-door lead time, direct from factory | air 90, sea 150, truck 45, charter 75 days (each within a factor 2–3) |
| Freight for a 1-tonne shipment | air 8, sea 1.5, truck 2.5, charter 6 USD/kg |
| Economies of scale | cost per kg falls 0.3% (± 0.2) for each 1% more weight |
| Late deliveries | about 10% of shipments after the promised date, typically by two weeks |

## Model

Three linked models (PyMC, NUTS, 4 chains × 1,000 draws, R̂ ≤ 1.01, no divergences), each with destination countries partially pooled and a random-walk year trend:

1. **Lead time** (purchase order to delivery, direct from factory): Student-t on log days, by mode × country.
2. **Promises**: chance of arriving after the promised date (logistic, per route × mode, with a separate trend per route), and days late when late (lognormal).
3. **Freight cost per kg**: Student-t on log USD/kg, by route × mode × country, with a weight elasticity per mode.

**Backtest:** all models refitted on shipments up to 2013 and checked against 2014–15. Air and sea lead times: 676 of 752 shipments inside their 90% ranges. Late shipments: both routes inside their (wide) ranges. Direct truck lead times failed (12 of 31), because those orders were booked differently in 2014–15; the page therefore uses air and sea for lead times, and says so.

## The interactive page

`report.qmd` renders to a single interactive web page (Quarto + Observable JS). It explains the model in plain language, has a live "expert meets data" demo (how often sea shipments are more than two weeks late, computed in the browser), shows what the model learned against the experts' priors and the backtest, and answers four what-if questions with sliders, recomputed in the browser from 1,000 posterior draws (`results/web.json`):

1. **When must we order?** Chance of arriving by a deadline per mode, and how far ahead to order for a chosen confidence.
2. **Air or sea?** Freight bill per mode for the shipment's weight, plus the expected cost of missing the deadline.
3. **Which route keeps its promise?** Chance of arriving more than N days late, per route and mode, for the destination.
4. **How much safety stock, and what if a disruption hits?** Reorder point from the lead-time uncertainty and demand, and the extra stock a disruption (share of shipments hit, days added) calls for.

A yellow bar at the top sets the destination and shipment weight; every answer follows it. South Africa is left out of the selector: much of its supply came from factories in the region, so its air and sea lanes are not comparable with the rest.

## Run it

```bash
pip install -r requirements.txt
python analysis.py        # first run fits 5 models (~15 min on 2 cores); later runs reuse results/cache/
quarto preview report.qmd # the interactive page (needs internet for the chart libraries)
python test_page.py       # optional headless check (pip install playwright; playwright install chromium)
```

The HI homepage imports `report.qmd`, `styles.css` and `results/*.json` from this repo on every publish (see `scripts/import-usecases.sh` there). The "Let's talk" link points to `../about.qmd`, which exists in the homepage repo.

## Caveats

- **Lead time includes production**: it runs from the purchase order to delivery, and is known only for shipments direct from the factory.
- **Promised dates are as recorded**: if they were revised along the way, lateness is understated.
- **Freight** only where the record has a freight bill and a weight of at least 10 kg.
- **2006–2015 data**: rates and transit times differ today. The method carries over to a client's own recent shipments.
- **Costs and consumption on the page are placeholders** the reader sets.
