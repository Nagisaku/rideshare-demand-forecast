# MongoDB aggregation pipelines

Five `mongosh` scripts, each answering a pattern-analysis question with a single aggregation pipeline over the serving collections. Every file starts with a short note explaining the query. Since `pipeline` is a plain array, you can either paste the whole script into `mongosh` (on the `rideshare` database) or paste just the array into MongoDB Compass's Aggregations tab.

| File | Question | Collections | Key operators |
| --- | --- | --- | --- |
| `A_hourly_profile_by_zone.js` | Average pickups by zone and hour in 2025; top 5 zones by daily volume with their busiest and quietest hours | `counts_15min`, `zones` | `$map` + `$slice` (96 slots to 24 hours), `$unwind` with index, two-stage `$group`, `$sortArray`, `$lookup` |
| `B_rain_vs_dry.js` | Pickups per zone per hour in rain, snow, and dry hours, weighted equally across all 24 hours of the day | `counts_15min`, `weather_hourly` | Pipeline `$lookup` (indexed), `$arrayElemAt`, `$switch` |
| `C_monthly_2024_vs_2025.js` | Monthly pickup totals and 2024 to 2025 year-over-year change | `counts_15min` | `$year`, `$month`, `$cond` |
| `D_model_vs_baseline_mae.js` | 2025 1-day MAE of the main model vs. the four-week average, overall and per zone | `predictions_2025` | `$range` + `$arrayElemAt` (expand 96 slots), `$facet` |
| `E_platform_share_by_zone.js` | Combined 2024-2025 Uber vs. Lyft share by zone | `counts_15min`, `zones` | Array `$sum` |

## Recorded results (November 5, 2026, read-only account)

**A. Hourly profile by zone** (846 ms)

| Zone | Name | Average daily pickups | Peak hour | Quietest hour |
| --- | --- | --- | --- | --- |
| 61 | Crown Heights North | 8,672 | 18:00 (532.6/h) | 4:00 (136.1/h) |
| 76 | East New York | 7,448 | 8:00 (458.3/h) | 3:00 (101.1/h) |
| 37 | Bushwick South | 7,375 | 23:00 (454.3/h) | 5:00 (166.7/h) |
| 255 | Williamsburg (North Side) | 6,695 | 22:00 (488.7/h) | 5:00 (87.0/h) |
| 112 | Greenpoint | 6,580 | 18:00 (429.4/h) | 4:00 (94.2/h) |

**B. Rain and snow vs. dry hours** (16.1 s, 1,070,184 zone-hours across 2024-2025)

| Weather | Average pickups per zone-hour | Zone-hours | vs. dry |
| --- | --- | --- | --- |
| rain | 133.58 | 45,148 | +11.9% |
| snow | 131.40 | 6,936 | +10.1% |
| dry | 119.40 | 1,018,100 | - |

Snow uses the same definition as the feature pipeline (`precipitation > 0` and `temperature <= 1 C`, near-analysis weather). Averaging equally across the 24 hours of the day keeps rain and snow well above dry hours, ruling out time-of-day confounding.

**C. Monthly totals, 2024 vs. 2025** (177 ms): 63,172,438 pickups in 2024 and 65,312,344 in 2025 (+3.4% YoY), matching the cleaning-stage totals. Monthly YoY changes: Jan +6.9%, Feb +1.8%, Mar -3.4%, Apr +0.7%, May +4.4%, Jun 0.0%, Jul +3.6%, Aug +2.5%, Sep +0.7%, Oct +8.3%, Nov +6.8%, Dec +8.8%.

**D. Main model vs. baseline MAE** (5.4 s, 2,137,440 rows): overall 2025 MAE is 5.1181 for `hgb2_fc24p` vs. 6.0460 for `four_week_avg` (15.3% lower), matching the Python-computed `metrics` collection to four decimal places. The model beats the baseline in 60 of 61 zones, led by Greenpoint (zone 112, +21.1%), Borough Park (zone 26, +20.6%), and Williamsburg North Side (zone 255, +19.6%). The only exception is Green-Wood Cemetery (zone 111, -0.1%, MAE 0.384).

**E. Platform share by zone** (543 ms): 92,960,076 Uber and 35,524,706 Lyft trips (128,484,782 total, matching the cleaned Brooklyn trip count). Overall Lyft share is 27.6%, highest in Windsor Terrace (35.4%), Columbia Street (34.9%), and Park Slope (33.7%), and lowest in Manhattan Beach (22.7%), Marine Park/Mill Basin (22.6%), and Borough Park (22.5%).
