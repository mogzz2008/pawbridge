# PawBridge: sponsor the wait

**Live:** https://mogzz2008.github.io/pawbridge/ · **Widget test page:** https://mogzz2008.github.io/pawbridge/widget.html

Entry for the Kaggle hackathon *PetFinder.my – AI Fur Good*. PawBridge is a digital sponsorship system that uses a long-stay adoption model to route donor money to the rescue pets most likely to wait **100+ days**, and to set each pet's funding goal from its expected time in care.

## What the ML does (not bolted on)
| Product decision | Model output |
|---|---|
| Which pets a donor sees first | LightGBM 5-class AdoptionSpeed model, P(no adoption after 100 days) |
| Each pet's funding goal (rescuer can't type it) | Expected days in care from class probabilities × documented monthly care cost + vaccine/neuter gaps, capped at 6 months |
| Where a sponsor pool goes | Ranking by P(long stay); overflow rolls to the next highest-wait pet |
| Whether a new listing may take money | 64-bit SimHash near-duplicate check against 10,237 existing descriptions |

Everything runs **client-side** in plain JavaScript (tree evaluator + TF-IDF logistic text score + SimHash). No server, no paid API.

## Validation (notebook/pawbridge_executed.ipynb)
5-fold **GroupKFold by RescuerID** on the 14,993-listing PetFinder.my Adoption Prediction starter data.

| Model | AUC (100+ days) | Brier | QWK (ranked) |
|---|---|---|---|
| Prior | 0.500 | 0.202 | – |
| Heuristic (rank only) | 0.656 | – | – |
| Logistic regression | 0.663 | 0.189 | 0.210 |
| Text-only TF-IDF LR | 0.637 | – | – |
| **LightGBM + text (deployed)** | **0.773** (95% CI 0.756–0.791) | 0.163 | 0.391 |

Calibration error 0.016. A random split inflates AUC to 0.821 (rescuer leakage), so we report the grouped number.
Allocation backtest (pool covers 20% of pets): **59.7%** of model-picked pets truly waited 100+ days vs 28.0% random, 39.9% oldest-first, 41.1% rule of thumb.

Robustness (notebook section 5b): lift over random is 2.63x at a 5% pool, 2.13x at 20% (rescuer-bootstrap 95% CI 2.01-2.29) and 1.58x at 50%; without `rescuer_count` it is 2.07x at 20%. AUC is 0.771 dogs / 0.775 cats and 0.74-0.78 across the five largest states. Holding out Selangor (and its rescuers) gives AUC 0.768 on Selangor but over-predicts its long-stay rate (33% vs 25%), so new regions need recalibration.

Match-pool projection (section 6b, simulated): in 500 random 200-pet catalogues, a RM5,000 pool funded in model order puts 70.6% of its ringgit on pets that truly waited 100+ days, vs 31.5% random and 45.9% oldest-first. The brand match pool runs in the sandbox on the live site with a fictional sponsor.
SimHash (Hamming ≤ 6): precision 0.895, recall 0.649 against TF-IDF cosine ≥ 0.9 near-duplicates.

## Cost
Static hosting on GitHub Pages (free) + on-device inference = **RM0** hosting/inference. Per 1,000 active users/month (base case): RM720 gross, RM39.60 payment fees (5.5%), **RM680 net to shelters**.

## Run locally
```bash
cd docs && python3 -m http.server 8765      # open http://127.0.0.1:8765
node --test tests/model.test.mjs             # JS ↔ Python parity (10 tests)
python3 tests/e2e.py http://127.0.0.1:8765/  # Playwright end-to-end (23 checks)
```
Retrain: put the starter `train.csv` in `data/` and run `python notebook/pawbridge.py`.

## Data & privacy
Only the public starter dataset is used; the live PetFinder.my site was never scraped. Demo catalog descriptions were filtered to remove rescuer names and contact details. Payments are **simulated** (sandbox receipts); pledges are stored only in the visitor's browser.

## License
Code MIT · docs CC BY 4.0.
