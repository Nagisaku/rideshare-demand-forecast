// C. Total pickups by month, 2024 against 2025, with the year-over-year change.
//    Collection: counts_15min (day_total is the total per zone per day). date is UTC midnight and stands for the New York calendar day, so $year / $month can be used directly.
const pipeline = [
  { $group: { _id: { $month: "$date" },
              y2024: { $sum: { $cond: [ { $eq: [ { $year: "$date" }, 2024 ] }, "$day_total", 0 ] } },
              y2025: { $sum: { $cond: [ { $eq: [ { $year: "$date" }, 2025 ] }, "$day_total", 0 ] } } } },
  { $project: { _id: 0, month: "$_id", y2024: 1, y2025: 1,
                change_pct: { $round: [ { $multiply: [ 100, { $divide: [ { $subtract: ["$y2025", "$y2024"] }, "$y2024" ] } ] }, 1 ] } } },
  { $sort: { month: 1 } }
];
const t0 = Date.now();
const rows = db.counts_15min.aggregate(pipeline).toArray();
let t24 = 0, t25 = 0;
rows.forEach(r => { t24 += r.y2024; t25 += r.y2025;
  print(`${String(r.month).padStart(2, "0")}\t2024 ${r.y2024.toLocaleString()}\t2025 ${r.y2025.toLocaleString()}\t${r.change_pct > 0 ? "+" : ""}${r.change_pct}%`); });
print(`total\t2024 ${t24.toLocaleString()}\t2025 ${t25.toLocaleString()}\t${(100 * (t25 / t24 - 1)).toFixed(1)}%\t${Date.now() - t0} ms`);
