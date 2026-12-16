import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { LongStayModel, simhash, hamming, buildFeatures, fundingGoal, expectedDays, nearDuplicates } from "../docs/js/model.js";
const root = new URL("..", import.meta.url).pathname;
const M = JSON.parse(readFileSync(root + "docs/model/longstay_lgbm.json"));
const T = JSON.parse(readFileSync(root + "docs/model/text_lr.json"));
const FX = JSON.parse(readFileSync(root + "tests/parity_fixtures.json"));
const model = new LongStayModel(M, T);

test("text score matches Python on 1,000 descriptions", () => {
  let maxd = 0;
  FX.desc.forEach((d, i) => { maxd = Math.max(maxd, Math.abs(model.textScore(d) - FX.text_score[i])); });
  assert.ok(maxd < 1e-4, "max diff " + maxd);
});
test("LightGBM probabilities match Python on 1,000 rows", () => {
  let maxd = 0;
  FX.rows.forEach((r, i) => { const p = model.rawPredict(r); p.forEach((v, k) => { maxd = Math.max(maxd, Math.abs(v - FX.pred[i][k])); }); });
  assert.ok(maxd < 1e-5, "max diff " + maxd);
});
test("SimHash matches Python", () => {
  FX.simhash.forEach((h, i) => assert.equal(simhash(FX.desc[i]), h));
});
test("hamming", () => { assert.equal(hamming("0000000000000000", "000000000000000f"), 4); });
test("probabilities sum to 1 and are finite on hostile input", () => {
  const cases = [{}, { Age: -5, Fee: 1e9, Quantity: 0, Description: "" }, { Age: "abc", PhotoAmt: NaN, Breed1: 99999, State: 1 }, { Description: "猫咪 很可爱 ".repeat(500) }, { Description: "<script>alert(1)<\/script>".repeat(30) }];
  for (const c of cases) {
    const f = buildFeatures(c, model); const p = model.predictFeatures(f);
    assert.equal(p.length, 5); assert.ok(Math.abs(p.reduce((a, b) => a + b) - 1) < 1e-9); p.forEach((v) => assert.ok(Number.isFinite(v) && v >= 0));
  }
});
test("funding goal is capped and adds medical gaps", () => {
  const g = fundingGoal({ Type: 1, Vaccinated: 2, Sterilized: 2 }, 10000);
  assert.equal(g.total, 540 + 150 + 70);
  const c = fundingGoal({ Type: 2, Vaccinated: 1, Sterilized: 1 }, 30);
  assert.equal(c.total, 50);
});
test("expected days bounded", () => { const d = expectedDays([0, 0, 0, 0, 1]); assert.equal(d, 150); });
test("near-duplicate finds an exact copy", () => {
  const h = simhash(FX.desc[0]);
  if (!h) return;
  const r = nearDuplicates(h, [["x", h], ["y", "ffffffffffffffff"]]);
  assert.equal(r[0].id, "x"); assert.equal(r[0].d, 0);
});
test("browser feature builder matches notebook features on 1,000 raw listings", () => {
  let worst = { d: 0 };
  FX.raw.forEach((raw, i) => {
    const f = buildFeatures(raw, model);
    FX.columns.forEach((c, j) => {
      const d = Math.abs(f[c] - FX.rows[i][j]);
      if (d > worst.d) worst = { d, c, i };
    });
  });
  assert.ok(worst.d < 1e-4, JSON.stringify(worst));
});
test("end-to-end: raw listing -> probabilities match Python", () => {
  let maxd = 0;
  FX.raw.forEach((raw, i) => { const p = model.predictFeatures(buildFeatures(raw, model)); p.forEach((v, k) => { maxd = Math.max(maxd, Math.abs(v - FX.pred[i][k])); }); });
  assert.ok(maxd < 1e-4, "max diff " + maxd);
});
