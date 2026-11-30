// E. Uber and Lyft shares (2024-2025 combined) by zone, with the 3 zones of highest and lowest Lyft share.
//    Collection: counts_15min (n_uber and n_lyft hold 96 slots each; $sum adds up the array directly).
const pipeline = [
  { $group: { _id: "$zone_id", uber: { $sum: { $sum: "$n_uber" } }, lyft: { $sum: { $sum: "$n_lyft" } } } },
  { $lookup: { from: "zones", localField: "_id", foreignField: "_id", as: "z" } },
  { $project: { _id: 0, zone_id: "$_id", zone: { $first: "$z.zone" }, uber: 1, lyft: 1,
                lyft_share_pct: { $round: [ { $multiply: [ 100, { $divide: ["$lyft", { $add: ["$uber", "$lyft"] }] } ] }, 1 ] } } },
  { $sort: { lyft_share_pct: -1 } }
];
const t0 = Date.now();
const rows = db.counts_15min.aggregate(pipeline).toArray();
const U = rows.reduce((s, r) => s + r.uber, 0), L = rows.reduce((s, r) => s + r.lyft, 0);
print(`all zones  uber ${U.toLocaleString()}  lyft ${L.toLocaleString()}  lyft share ${(100 * L / (U + L)).toFixed(1)}%`);
print("highest Lyft share:"); rows.slice(0, 3).forEach(r => print(`  ${r.zone_id}\t${r.zone}\t${r.lyft_share_pct}%`));
print("lowest Lyft share:");  rows.slice(-3).forEach(r => print(`  ${r.zone_id}\t${r.zone}\t${r.lyft_share_pct}%`));
print(`${rows.length} zones, ${Date.now() - t0} ms`);
