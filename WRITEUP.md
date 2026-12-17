# PawBridge: Sponsor the Wait

**Live:** https://mogzz2008.github.io/pawbridge/ · **Code:** https://github.com/mogzz2008/pawbridge

## The problem
A "Donate Now" button asks for money without showing who needs it. Meanwhile the pets that cost shelters the most are the ones nobody notices: in PetFinder.my's starter data, **28% of listings were still not adopted after 100 days**. Every extra day is food, shelter and vet care. PawBridge turns that hidden cost into a simple offer: *sponsor the wait*.

## The system
Three surfaces, all static, with the model in the browser:

1. **Donor matching.** A donor picks species, age and personality. Pets are ranked by personal fit *and* by the model's probability that the pet will wait 100+ days, with a slider to weight need more heavily. Each pet shows its predicted wait, its goal and how much is funded.
2. **Rescuer studio.** A rescuer enters any listing. The model returns the probability of a long wait, the full 5-class wait distribution, the expected days in care, and a **funding goal it sets itself**. It shows which features push risk up or down, suggests quick wins (photos, vaccination, neutering), and runs a copy-paste check before the card can take money. One click publishes a sponsor card and produces an embed snippet.
3. **Drop-in widget.** One `<div>` and one `<script>` add a live "Sponsor the wait" card to any listing page, shown on our test page, never the live PetFinder.my site.

## Why this concept
*Donation-impact prediction* needs donation logs shelters lack; *engagement-funded giving* rewards clicks bots can farm. *Sponsor-a-pet matching* fits how Malaysian shelters already raise money (SPCA Selangor sells sponsorships at RM90/month per dog, RM50 per cat), and adoption speed is something the starter data can validate. So the model sits inside the money flow.

## How data science does the work
**Long-stay model.** LightGBM multiclass on AdoptionSpeed (5 classes), using listing-time features a browser can compute: age, breed, colour, size, health and vet status, fee, photo and video counts, description length, name, and the rescuer's listing count, plus a TF-IDF logistic "text score" from the description. Its probabilities drive three product decisions:
- **Ranking:** P(100+ days) is the need weight in matching and allocation.
- **Goals:** expected days in care = Σ p(class) × class mid-point (0.5, 4, 19, 60, 150 days). Goal = min(6 months, expected days / 30) × monthly care rate (RM90 dog, RM50 cat), plus RM150 if unvaccinated and RM70 (dog) / RM30 (cat) if not neutered. Because the model sets the goal, a rescuer cannot inflate the ask.
- **Overflow:** when a gift exceeds a pet's remaining goal, the extra rolls to the next highest-wait pet still short of its goal.

**Integrity check.** A 64-bit SimHash over word 3-shingles (FNV-1a) compares a new description with 10,237 existing ones. A near-duplicate (Hamming ≤ 6) holds the card for manual review. Copied listings are a common pattern in donation scams.

## Validation
All scores use **5-fold GroupKFold by RescuerID**, so a rescuer never appears in both train and validation, and the text score is computed with nested out-of-fold predictions.

| Model | AUC (100+ days) | Brier | QWK |
|---|---|---|---|
| Prior | 0.500 | 0.202 | – |
| Rule of thumb (older, unsterilised, few photos) | 0.656 | – | – |
| Logistic regression | 0.663 | 0.189 | 0.210 |
| Text only | 0.637 | – | – |
| **LightGBM + text (deployed)** | **0.773** | 0.163 | 0.391 |

- 95% CI for the deployed AUC, resampling rescuers: **0.756–0.791**. Gain over logistic regression: +0.086 to +0.133.
- Calibration error (ECE) for P(long stay): **0.016**.
- A random split reports AUC 0.821. That is rescuer leakage, so we report the grouped score.
- Ablations: without rescuer count AUC is 0.757; without the text score 0.772; without breed/state/colour 0.763.
- **Does the money reach the right pets?** If a pool covers 20% of pets, **59.7%** of model-picked pets truly waited 100+ days, versus 28.0% random, 39.9% oldest-first and 41.1% rule of thumb: 2.1× random (95% CI 2.0–2.3×).
- **Pool size:** lift is 2.6× at a 5% pool and 1.6× at 50%. Without rescuer count (it may count later listings) it is 2.1× at 20%.
- **Fairness:** AUC is 0.771 for dogs and 0.775 for cats, 0.74–0.78 across the five largest states. The 20% pool goes 63% to dogs, who are 58% of long-stayers.
- **New-state transfer:** trained with Selangor and its rescuers held out, AUC on Selangor is 0.768 (vs 0.778), but predicted risk runs high (33% vs 25%). New regions need recalibration before goals go live.
- SimHash at Hamming ≤ 6: precision 0.895, recall 0.649 against TF-IDF cosine ≥ 0.9. 17 near-duplicate pairs came from different rescuers.
- **Error analysis:** the weakest slices are pets aged 4–12 months (AUC 0.725) and one-off rescuers (0.727). Missed long-stayers are mostly young animals (63% ≤ 3 months) from high-volume rescuers, where the model is too confident of a quick adoption. Because of this, a low predicted risk lowers a goal but never removes it: every pet keeps a goal of at least its vet gaps plus its expected care.
- **Browser parity:** 10 unit tests confirm the JavaScript model, text score and SimHash match Python on 1,000 listings.

## Who pays, and how money reaches shelters
- **Donors** sponsor a pet monthly (RM10, 30, 50 or 90) or give once. RM30 is SPCA Selangor's stated cost to feed and shelter a rescued pet for a month, so gifts are shown as *care-days*.
- **Brand sponsors** (pet food, vets, insurers) fund a **match pool**: gifts to pets at 50%+ predicted long-wait risk are matched 1:1, capped at RM150 per pet and at the goal. It works in the sandbox with a fictional sponsor; the brand sees pets reached, never donor data.
- Checkout runs on the **shelter's or PetFinder.my's own payment-gateway account** (FPX, card, DuitNow). PawBridge never holds funds. Gateway fees (Stripe Malaysia: 3% + RM1 per domestic card payment) come out of the gift.
- **Safeguards:** model-set goal caps, overflow routing, SimHash copy-paste holds, and a velocity check that asks for a press-and-hold confirmation after 4 sponsorships in a minute. Only paid actions count, so there are no free-click metrics to game.

## What is simulated
Payment processing, payouts, the match-pool money and its sponsor, and starting funding levels are simulated. The model, goals, ranking, integrity check, allocation and receipts are real and run on fresh inputs, including listings a judge types in.

## Cost per 1,000 active users vs. funds raised
Hosting is static and free (GitHub Pages), and inference runs on the visitor's device, so hosting and inference cost **RM0**. The only cost is payment fees.

| Scenario | Donors / 1,000 users | Gross | Payment fees | Net to shelters |
|---|---|---|---|---|
| Low (8% reach checkout × 10% convert, RM30) | 8 | RM240 | RM15 | RM225 |
| **Base (15% × 12%, RM40)** | 18 | RM720 | RM40 | **RM680** |
| High (25% × 14%, RM50) | 35 | RM1,750 | RM88 | RM1,662 |

Conversion is anchored to M+R Benchmarks 2024 (donation pages convert 12%, 10% on mobile). Bandwidth is about 4.7 GB per 1,000 users, within the 100 GB free allowance. Even in the low case, costs are about 6% of funds.


## Malaysian shelter & PetFinder.my rollout playbook (plan; projections, not results)
**Drop-in spec.** One tag per listing, no backend changes: `<script type="module" src=".../embed.js" data-listing='{"Type":1,...}'></script>`. **PDPA:** the ~1.3 MB model runs in the visitor's browser; listing data is not sent anywhere; no cookies, no stored personal data. **No JavaScript:** nothing renders and the page's own donate and adopt buttons remain.

**Unit economics by tier (modeled):** 40 listing views per listing per month, base scenario (1.8 donors per 100 views, RM40 average gift), Stripe Malaysia fees 3% + RM1, hosting and inference RM0.

| Tier | Listings / month | Gross / month | Net to shelter care |
|---|---|---|---|
| Small rescue | 30 | RM864 | RM816 |
| Mid-size SPCA-tier shelter | 200 | RM5,760 | RM5,443 |
| PetFinder.my platform-wide | 10,000 | RM288,000 | RM272,160 |

**90-day pilot.** Days 1–14: 2–3 Klang Valley shelters, test-mode gateway. Days 15–75: live, listings randomised to model order or newest-first. Days 76–90: read-out. **Success:** ≥15% relative reduction in 100+ day stays for the sponsored cohort vs. matched control; ≥85% of funds reach shelter care; conversion ≥10% of checkout opens. **Stop:** integrity holds exceed 10% of a shelter's listings, one donor or device funds >30% of a card, conversion stays under 5% for 3 weeks, the model arm raises less than control, or a shelter opts out (cards removed within 1 working day).

## Limits and next steps
The model was trained on 2019 listings, so it should be retrained quarterly. "100+ days" is censored, so we assume 150 days and show 120/240-day sensitivity (median goal RM235–285). Quick-win tips are associations, not causal effects. Shelters can override any goal. Next: run the 90-day pilot.
