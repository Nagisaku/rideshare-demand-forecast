// A. Average pickups by zone and hour (2025): each hour is the sum of its four 15-minute slots, averaged over days.
//    Returns the 5 zones with the highest average daily pickups and the peak and lowest hour of each (New York local time).
//    Collection: counts_15min (one document per zone per day; n_total holds the 96 slots).
//    Usage: paste the whole file into mongosh (database rideshare), or paste only the pipeline array into the Compass Aggregations tab.
const pipeline = [
  { $match: { date: { $gte: ISODate("2025-01-01"), $lt: ISODate("2026-01-01") } } },
  { $project: {
      zone_id: 1,
      hours: { $map: { input: { $range: [0, 24] }, as: "h",
               in: { $sum: { $slice: ["$n_total", { $multiply: ["$$h", 4] }, 4] } } } } } },
  { $unwind: { path: "$hours", includeArrayIndex: "hour" } },
  { $group: { _id: { zone_id: "$zone_id", hour: "$hour" }, mean_pickups: { $avg: "$hours" } } },
  { $group: { _id: "$_id.zone_id",
              mean_daily: { $sum: "$mean_pickups" },
              profile: { $push: { hour: "$_id.hour", mean: { $round: ["$mean_pickups", 1] } } } } },
  { $sort: { mean_daily: -1 } },
  { $limit: 5 },
  { $lookup: { from: "zones", localField: "_id", foreignField: "_id", as: "z" } },
  { $project: {
      _id: 0, zone_id: "$_id", zone: { $first: "$z.zone" },
      mean_daily: { $round: ["$mean_daily", 0] },
      peak: { $first: { $sortArray: { input: "$profile", sortBy: { mean: -1 } } } },
      quiet: { $first: { $sortArray: { input: "$profile", sortBy: { mean: 1 } } } },
      profile: { $sortArray: { input: "$profile", sortBy: { hour: 1 } } } } }
];
const t0 = Date.now();
const rows = db.counts_15min.aggregate(pipeline).toArray();
rows.forEach(r => print(`${r.zone_id}\t${r.zone}\tmean/day ${r.mean_daily}\tpeak ${r.peak.hour}:00 (${r.peak.mean}/h)\tquiet ${r.quiet.hour}:00 (${r.quiet.mean}/h)`));
print(`${rows.length} zones, ${Date.now() - t0} ms`);
