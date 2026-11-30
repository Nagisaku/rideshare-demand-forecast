// D. MAE of the main model against the four-week-average baseline (2025, 1 day ahead, h = 96), overall and by zone.
//    Collection: predictions_2025 (one document per zone per day per horizon; y_true and pred.<model> hold 96 values each).
//    The overall MAE should match the metrics collection (computed in Python): hgb2_fc24p 5.1181, four_week_avg 6.0460.
const MODEL = "hgb2_fc24p", BASELINE = "four_week_avg";
const pipeline = [
  { $match: { horizon: 96 } },
  { $project: {
      zone_id: 1,
      rows: { $map: { input: { $range: [0, 96] }, as: "i",
              in: { y: { $arrayElemAt: ["$y_true", "$$i"] },
                    m: { $arrayElemAt: [`$pred.${MODEL}`, "$$i"] },
                    b: { $arrayElemAt: [`$pred.${BASELINE}`, "$$i"] } } } } } },
  { $unwind: "$rows" },
  { $facet: {
      overall: [
        { $group: { _id: null, n: { $sum: 1 },
                    mae_model: { $avg: { $abs: { $subtract: ["$rows.m", "$rows.y"] } } },
                    mae_baseline: { $avg: { $abs: { $subtract: ["$rows.b", "$rows.y"] } } } } } ],
      by_zone: [
        { $group: { _id: "$zone_id", n: { $sum: 1 },
                    mae_model: { $avg: { $abs: { $subtract: ["$rows.m", "$rows.y"] } } },
                    mae_baseline: { $avg: { $abs: { $subtract: ["$rows.b", "$rows.y"] } } } } },
        { $project: { _id: 0, zone_id: "$_id", n: 1,
                      mae_model: { $round: ["$mae_model", 3] }, mae_baseline: { $round: ["$mae_baseline", 3] },
                      improvement_pct: { $round: [ { $multiply: [ 100, { $divide: [ { $subtract: ["$mae_baseline", "$mae_model"] }, "$mae_baseline" ] } ] }, 1 ] } } },
        { $sort: { improvement_pct: -1 } } ] } }
];
const t0 = Date.now();
const res = db.predictions_2025.aggregate(pipeline).toArray()[0];
const o = res.overall[0];
print(`overall  n ${o.n.toLocaleString()}  MAE ${MODEL} ${o.mae_model.toFixed(4)}  MAE ${BASELINE} ${o.mae_baseline.toFixed(4)}  improvement ${(100 * (1 - o.mae_model / o.mae_baseline)).toFixed(1)}%`);
const z = res.by_zone;
print(`by zone: best 3`); z.slice(0, 3).forEach(r => print(`  ${r.zone_id}\t${r.mae_model}\tvs ${r.mae_baseline}\t+${r.improvement_pct}%`));
print(`by zone: worst 3`); z.slice(-3).forEach(r => print(`  ${r.zone_id}\t${r.mae_model}\tvs ${r.mae_baseline}\t${r.improvement_pct}%`));
print(`${z.filter(r => r.improvement_pct > 0).length} of ${z.length} zones better than the baseline, ${Date.now() - t0} ms`);
