// B. Pickups in rain, snow and dry hours (2024-2025, near-analysis weather hrrr_analysis).
//    counts_15min is joined to weather_hourly with $lookup on (zone_id, date, source) and paired hour by hour.
//    The mean is taken by (weather, hour) first and then averaged over the 24 hours with equal weight, so that rain falling mostly at certain hours does not bias the result.
//    Collections: counts_15min + weather_hourly.
const pipeline = [
  { $lookup: { from: "weather_hourly",
               let: { z: "$zone_id", d: "$date" },
               pipeline: [
                 { $match: { $expr: { $and: [ { $eq: ["$zone_id", "$$z"] }, { $eq: ["$date", "$$d"] },
                                              { $eq: ["$source", "analysis"] } ] } } },
                 { $project: { _id: 0, is_rain: 1, is_snow: 1 } } ],
               as: "w" } },
  { $unwind: "$w" },
  { $project: {
      hours: { $map: { input: { $range: [0, 24] }, as: "h",
               in: { hour: "$$h",
                     pickups: { $sum: { $slice: ["$n_total", { $multiply: ["$$h", 4] }, 4] } },
                     rain: { $arrayElemAt: ["$w.is_rain", "$$h"] },
                     snow: { $arrayElemAt: ["$w.is_snow", "$$h"] } } } } } },
  { $unwind: "$hours" },
  { $project: {
      hour: "$hours.hour", pickups: "$hours.pickups",
      weather: { $switch: { branches: [ { case: { $eq: ["$hours.snow", 1] }, then: "snow" },
                                        { case: { $eq: ["$hours.rain", 1] }, then: "rain" } ],
                            default: "dry" } } } },
  { $group: { _id: { weather: "$weather", hour: "$hour" }, mean_pickups: { $avg: "$pickups" }, n: { $sum: 1 } } },
  { $group: { _id: "$_id.weather",
              mean_hourly_pickups: { $avg: "$mean_pickups" },     // equal weight per hour of day
              zone_hours: { $sum: "$n" } } },
  { $project: { _id: 0, weather: "$_id", mean_hourly_pickups: { $round: ["$mean_hourly_pickups", 2] }, zone_hours: 1 } },
  { $sort: { mean_hourly_pickups: -1 } }
];
const t0 = Date.now();
const rows = db.counts_15min.aggregate(pipeline).toArray();
const dry = rows.find(r => r.weather === "dry");
rows.forEach(r => print(`${r.weather}\tmean pickups per zone-hour ${r.mean_hourly_pickups}\t(${r.zone_hours} zone-hours)` +
                        (dry && r.weather !== "dry" ? `\tvs dry ${(100 * (r.mean_hourly_pickups / dry.mean_hourly_pickups - 1)).toFixed(1)}%` : "")));
print(`${Date.now() - t0} ms`);
