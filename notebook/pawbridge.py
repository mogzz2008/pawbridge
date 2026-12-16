# %% [markdown]
# # PawBridge — sponsor the wait: long-stay risk, care-cost goals and listing-integrity checks
# **PetFinder.my – AI Fur Good.** This notebook trains and validates every model that runs (client-side, in the browser) in the live PawBridge system.
#
# 1. **Long-stay model**: predicts, at listing time, how long a pet is likely to wait for adoption (PetFinder AdoptionSpeed, 5 classes). Its probabilities become (a) an *expected days in care*, (b) a model-set **funding goal** (rescuers cannot inflate it), and (c) a *need* weight that routes sponsor money to pets who will wait longest.
# 2. **Allocation backtest**: does routing sponsor money by model risk actually reach the pets who waited 100+ days, versus random or simple heuristics?
# 3. **Listing-integrity check**: SimHash near-duplicate detection of descriptions across different rescuers (copy-paste listings are a classic donation-scam pattern).
# 4. **Unit economics**: hosting + inference cost per 1,000 active users vs. expected funds.
#
# Validation is **GroupKFold by RescuerID** throughout: the same rescuer never appears in train and validation, so scores reflect a *new* rescuer's listing.

# %%
import os, re, json, math, time
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.model_selection import GroupKFold, KFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, log_loss, cohen_kappa_score, brier_score_loss
import lightgbm as lgb
SEED = 42
np.random.seed(SEED)

CANDIDATES = [
    "/kaggle/input/petfinder-ai-fur-good/petfinder-adoption-prediction/train/train.csv",
    "/kaggle/input/petfinder-ai-fur-good/petfinder-adoption-prediction/train.csv",
    "/kaggle/input/petfinder-adoption-prediction/train/train.csv",
    "data/train.csv", "../data/train.csv", "train.csv", "../input/petfinder-adoption-prediction/train/train.csv",
]
TRAIN = next(p for p in CANDIDATES if os.path.exists(p))
OUT = os.environ.get("PB_OUT", "artifacts"); os.makedirs(OUT, exist_ok=True)
FIG = os.path.join(OUT, "fig"); os.makedirs(FIG, exist_ok=True)
FAST = os.environ.get("PB_FAST", "0") == "1"
df = pd.read_csv(TRAIN)
print("source:", TRAIN, df.shape)
print(df.AdoptionSpeed.value_counts(normalize=True).sort_index().round(3).to_dict())

# %% [markdown]
# ## 1. Target and care-time mapping
# AdoptionSpeed: 0 = same day, 1 = 1–7 days, 2 = 8–30 days, 3 = 31–90 days, 4 = no adoption after 100 days (right-censored).
# We convert class probabilities to **expected days in care** with class mid-points; class 4 is censored, so we assume **150 days** and report sensitivity at 120 and 240.

# %%
DAYS = np.array([0.5, 4.0, 19.0, 60.0, 150.0])
y = df.AdoptionSpeed.values
long_stay = (y == 4).astype(int)
groups = df.RescuerID.values
print("long-stay base rate:", long_stay.mean().round(3), "| rescuers:", df.RescuerID.nunique())
rc = df.RescuerID.map(df.RescuerID.value_counts())
print("listings per rescuer: median", rc.median(), "max", rc.max(), "| top-10 rescuers hold", round(df.RescuerID.value_counts().head(10).sum()/len(df),3), "of rows")

# %% [markdown]
# ## 2. Browser-computable features
# Every feature below can be computed in the browser from a listing form (no server). Text is a TF-IDF logistic "text score" whose vocabulary and weights ship as JSON.

# %%
def tokens(s):
    return [t for t in re.findall(r"[a-z]+", str(s).lower()) if len(t) >= 2]

def base_features(d):
    f = pd.DataFrame(index=d.index)
    for c in ["Type","Age","Gender","MaturitySize","FurLength","Vaccinated","Dewormed","Sterilized","Health","Quantity","Fee","VideoAmt","PhotoAmt","Color1","Color2","Breed1","Breed2","State"]:
        f[c] = d[c].astype(float)
    desc = d.Description.fillna("")
    f["desc_len"] = desc.str.len().astype(float)
    f["desc_words"] = desc.map(lambda s: len(tokens(s))).astype(float)
    name = d.Name.fillna("").astype(str)
    f["has_name"] = (name.str.strip().str.len() > 0).astype(float)
    f["name_len"] = name.str.len().astype(float)
    f["is_mixed"] = ((d.Breed1 == 307) | ((d.Breed2 > 0) & (d.Breed2 != d.Breed1))).astype(float)
    f["n_colors"] = ((d.Color1 > 0).astype(int) + (d.Color2 > 0).astype(int) + (d.Color3 > 0).astype(int)).astype(float)
    f["fee_free"] = (d.Fee == 0).astype(float)
    f["rescuer_count"] = d.RescuerID.map(d.RescuerID.value_counts()).astype(float)
    return f

X0 = base_features(df)
CATS = ["Breed1", "State", "Color1"]
docs = df.Description.fillna("").values
print(X0.shape, list(X0.columns))

# %% [markdown]
# ### Text model (nested out-of-fold so the stacked feature never sees its own label)

# %%
def make_tfidf():
    return TfidfVectorizer(analyzer=tokens, min_df=5, max_features=3000, sublinear_tf=True, norm="l2", smooth_idf=True)

def text_oof(train_idx, val_idx, C=1.0):
    v = make_tfidf(); Xt = v.fit_transform(docs[train_idx])
    m = LogisticRegression(C=C, max_iter=2000); m.fit(Xt, long_stay[train_idx])
    return m.decision_function(v.transform(docs[val_idx]))

gkf = GroupKFold(n_splits=5)
FOLDS = list(gkf.split(X0, y, groups))

# %% [markdown]
# ## 3. Models compared (same 5 group folds)
# * **B0 prior**: training-fold class frequencies.
# * **B1 heuristic**: hand rule a shelter might use: older, un-sterilised, few photos → longer wait (scored, not fitted).
# * **B2 logistic regression** on standardised base features (no text).
# * **B3 text-only** TF-IDF logistic.
# * **M1 LightGBM** (multiclass) on base features + nested-OOF text score: *the deployed model*.

# %%
LGB_PARAMS = dict(objective="multiclass", num_class=5, learning_rate=0.05, num_leaves=15, min_data_in_leaf=40,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED,
                  max_cat_to_onehot=4, cat_smooth=20, min_data_per_group=50, num_threads=4)
N_ROUNDS = 260

def heuristic_score(f):
    return (np.clip(f.Age, 0, 60)/12.0 + (f.Sterilized == 1)*0.8 + (f.PhotoAmt <= 1)*0.8 + (f.Type == 1)*0.3 + (f.MaturitySize >= 3)*0.4 - (f.Age <= 3)*0.6)

def run_cv(folds, X=X0, nested=True):
    P = {k: np.zeros((len(df), 5)) for k in ["prior","lr","lgb"]}
    S = {"text": np.zeros(len(df))}
    for k, (tr, va) in enumerate(folds):
        tfeat_tr = np.zeros(len(tr))
        for itr, iva in GroupKFold(n_splits=4).split(tr, y[tr], groups[tr]):
            tfeat_tr[iva] = text_oof(tr[itr], tr[iva])
        tfeat_va = text_oof(tr, va)
        S["text"][va] = tfeat_va
        P["prior"][va] = np.bincount(y[tr], minlength=5) / len(tr)
        num = [c for c in X.columns if c not in CATS]
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
        lr.fit(X.iloc[tr][num], y[tr]); P["lr"][va] = lr.predict_proba(X.iloc[va][num])
        Xtr = X.iloc[tr].copy(); Xtr["text_score"] = tfeat_tr
        Xva = X.iloc[va].copy(); Xva["text_score"] = tfeat_va
        m = lgb.train(LGB_PARAMS, lgb.Dataset(Xtr, y[tr], categorical_feature=CATS), num_boost_round=N_ROUNDS)
        P["lgb"][va] = m.predict(Xva)
    return P, S

t0 = time.time()
P, S = run_cv(FOLDS)
print("group-CV done in %.0fs" % (time.time() - t0))

# %%
def qwk(yt, p): return cohen_kappa_score(yt, p.argmax(1), weights="quadratic")
def exp_class_qwk(yt, p):
    e = p @ np.arange(5); cuts = np.quantile(e, np.cumsum(np.bincount(yt, minlength=5))[:-1] / len(yt))
    return cohen_kappa_score(yt, np.digitize(e, cuts), weights="quadratic")
def ece(yt, p, bins=10):
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1); e = 0
    for b in range(bins):
        mk = idx == b
        if mk.any(): e += mk.mean() * abs(p[mk].mean() - yt[mk].mean())
    return e

h = heuristic_score(X0).values
rows = []
rows.append(dict(model="B0 prior", logloss=log_loss(y, P["prior"]), auc_long=0.5, brier_long=brier_score_loss(long_stay, P["prior"][:,4]), qwk_argmax=qwk(y, P["prior"]), qwk_rank=np.nan))
rows.append(dict(model="B1 heuristic (rank only)", logloss=np.nan, auc_long=roc_auc_score(long_stay, h), brier_long=np.nan, qwk_argmax=np.nan, qwk_rank=np.nan))
rows.append(dict(model="B2 logistic (base feats)", logloss=log_loss(y, P["lr"]), auc_long=roc_auc_score(long_stay, P["lr"][:,4]), brier_long=brier_score_loss(long_stay, P["lr"][:,4]), qwk_argmax=qwk(y, P["lr"]), qwk_rank=exp_class_qwk(y, P["lr"])))
rows.append(dict(model="B3 text-only TF-IDF LR", logloss=np.nan, auc_long=roc_auc_score(long_stay, S["text"]), brier_long=np.nan, qwk_argmax=np.nan, qwk_rank=np.nan))
rows.append(dict(model="M1 LightGBM + text (deployed)", logloss=log_loss(y, P["lgb"]), auc_long=roc_auc_score(long_stay, P["lgb"][:,4]), brier_long=brier_score_loss(long_stay, P["lgb"][:,4]), qwk_argmax=qwk(y, P["lgb"]), qwk_rank=exp_class_qwk(y, P["lgb"])))
res = pd.DataFrame(rows).set_index("model").round(4)
print(res.to_string())
print("ECE long-stay (M1):", round(ece(long_stay, P["lgb"][:,4]), 4))

# %% [markdown]
# ### Bootstrap confidence intervals (resampling rescuers, not rows)

# %%
rng = np.random.default_rng(SEED)
resc = df.RescuerID.values; uniq = np.unique(resc)
pos = {r: np.where(resc == r)[0] for r in uniq} if False else pd.Series(np.arange(len(df))).groupby(resc).apply(np.array).to_dict()
def boot(fn, B=200):
    vals = []
    for _ in range(B):
        pick = rng.choice(uniq, len(uniq), replace=True); ix = np.concatenate([pos[r] for r in pick])
        vals.append(fn(ix))
    return np.percentile(vals, [2.5, 97.5])
ci_auc = boot(lambda ix: roc_auc_score(long_stay[ix], P["lgb"][ix,4]))
ci_auc_lr = boot(lambda ix: roc_auc_score(long_stay[ix], P["lr"][ix,4]))
ci_dauc = boot(lambda ix: roc_auc_score(long_stay[ix], P["lgb"][ix,4]) - roc_auc_score(long_stay[ix], P["lr"][ix,4]))
print("AUC M1 95% CI:", ci_auc.round(3), "| B2:", ci_auc_lr.round(3), "| M1-B2 delta CI:", ci_dauc.round(3))

# %% [markdown]
# ### Leakage check: random KFold vs GroupKFold
# Random splits put the same rescuer (often posting near-identical litters) in both train and validation, inflating scores. We report the group number.

# %%
kf_folds = list(KFold(5, shuffle=True, random_state=SEED).split(X0))
P_rand, S_rand = run_cv(kf_folds)
leak = pd.DataFrame({"split": ["GroupKFold(rescuer)", "random KFold"],
                     "auc_long": [roc_auc_score(long_stay, P["lgb"][:,4]), roc_auc_score(long_stay, P_rand["lgb"][:,4])],
                     "qwk_argmax": [qwk(y, P["lgb"]), qwk(y, P_rand["lgb"])],
                     "qwk_rank": [exp_class_qwk(y, P["lgb"]), exp_class_qwk(y, P_rand["lgb"])]}).round(4)
print(leak.to_string(index=False))


# %% [markdown]
# ### Ablation: how much does each feature group carry?
# rescuer_count (how many listings the rescuer has posted) is the top feature. On the live platform it is known at listing time, but in this historical dump it counts *all* of a rescuer's listings, including later ones, so we also report the model without it.

# %%
def cv_lgb_only(drop):
    out = np.zeros((len(df), 5))
    for tr, va in FOLDS:
        tfeat_tr = np.zeros(len(tr))
        for itr, iva in GroupKFold(n_splits=4).split(tr, y[tr], groups[tr]):
            tfeat_tr[iva] = text_oof(tr[itr], tr[iva])
        dc = [c for c in drop if c != "text"]
        Xtr = X0.iloc[tr].drop(columns=dc).copy(); Xtr["text_score"] = tfeat_tr
        Xva = X0.iloc[va].drop(columns=dc).copy(); Xva["text_score"] = S["text"][va]
        if "text" in drop: Xtr = Xtr.drop(columns=["text_score"]); Xva = Xva.drop(columns=["text_score"])
        cats = [c for c in CATS if c in Xtr.columns]
        m = lgb.train(LGB_PARAMS, lgb.Dataset(Xtr, y[tr], categorical_feature=cats), num_boost_round=N_ROUNDS)
        out[va] = m.predict(Xva)
    return out
abl_rows = [dict(variant="full model", auc_long=roc_auc_score(long_stay, P["lgb"][:,4]), qwk_rank=exp_class_qwk(y, P["lgb"]))]
ABL_P = {}
for nm, drop in [("- rescuer_count", ["rescuer_count"]), ("- text score", ["text"]), ("- breed/state/colour categoricals", ["Breed1","Breed2","State","Color1","Color2"])]:
    pp = cv_lgb_only(drop)
    ABL_P[nm] = pp
    abl_rows.append(dict(variant=nm, auc_long=roc_auc_score(long_stay, pp[:,4]), qwk_rank=exp_class_qwk(y, pp)))
abl = pd.DataFrame(abl_rows).round(4); print(abl.to_string(index=False))

# %% [markdown]
# ### Calibration of P(long stay)

# %%
p4 = P["lgb"][:,4]
edges = np.linspace(0, 1, 11); mids = []; obs = []; cnt = []
for a, b in zip(edges[:-1], edges[1:]):
    mk = (p4 >= a) & (p4 < b)
    if mk.sum() >= 20: mids.append(float(p4[mk].mean())); obs.append(float(long_stay[mk].mean())); cnt.append(int(mk.sum()))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot([0,1],[0,1],"--",color="#999"); ax[0].plot(mids, obs, "o-", color="#ff6b4a")
ax[0].set_xlabel("predicted P(no adoption in 100 days)"); ax[0].set_ylabel("observed rate"); ax[0].set_title("Calibration (group-CV OOF)")
ax[1].hist(p4[long_stay==0], bins=40, alpha=.6, label="adopted within 90d", color="#3aa6ff"); ax[1].hist(p4[long_stay==1], bins=40, alpha=.6, label="waited 100+d", color="#ff6b4a")
ax[1].legend(); ax[1].set_title("Score separation"); plt.tight_layout(); plt.savefig(FIG + "/calibration.png", dpi=130); plt.close()
print(list(zip(np.round(mids,3), np.round(obs,3), cnt)))

# %% [markdown]
# ## 4. Error analysis
# Where does the model fail? Slices by species, age, photos, rescuer size and state; plus the worst misses.

# %%
def slice_auc(m):
    if m.sum() < 80 or long_stay[m].min() == long_stay[m].max(): return np.nan
    return roc_auc_score(long_stay[m], p4[m])
sl = []
for name, mask in [("dogs", df.Type==1), ("cats", df.Type==2), ("age <=3 mo", df.Age<=3), ("age 4-12 mo", (df.Age>3)&(df.Age<=12)), ("age >12 mo", df.Age>12),
                   ("0 photos", df.PhotoAmt==0), ("1-2 photos", df.PhotoAmt.between(1,2)), ("3+ photos", df.PhotoAmt>=3),
                   ("one-off rescuer (1 listing)", rc==1), ("small rescuer (2-10)", rc.between(2,10)), ("large rescuer (>10)", rc>10),
                   ("Selangor", df.State==41326), ("Kuala Lumpur", df.State==41401), ("other states", ~df.State.isin([41326,41401])),
                   ("short description (<20 words)", X0.desc_words<20)]:
    m = np.asarray(mask)
    sl.append(dict(slice=name, n=int(m.sum()), long_rate=round(long_stay[m].mean(),3), auc=round(slice_auc(m),3), mean_pred=round(p4[m].mean(),3)))
sl = pd.DataFrame(sl); print(sl.to_string(index=False))

# %%
err = df.assign(p_long=p4)[["PetID","Type","Age","PhotoAmt","Fee","Quantity","AdoptionSpeed","p_long"]].copy()
err["rescuer_count"] = rc.values
fn = err[(err.AdoptionSpeed==4)].sort_values("p_long").head(8)
fp = err[(err.AdoptionSpeed<=1)].sort_values("p_long", ascending=False).head(8)
print("Missed long-stayers (lowest predicted risk but waited 100+ days):"); print(fn.to_string(index=False))
print("False alarms (highest predicted risk but adopted within a week):"); print(fp.to_string(index=False))
miss = err[(err.AdoptionSpeed==4)&(err.p_long<0.2)]
print("missed long-stayers with p<0.2:", len(miss), "| share age<=3mo:", round((miss.Age<=3).mean(),3), "| share from large rescuers:", round((miss.rescuer_count>10).mean(),3))

# %% [markdown]
# ## 5. Allocation backtest: does model-routed money reach the pets who wait?
# Scenario: a sponsor pool can cover **20% of listed pets**. We pick pets by (a) random, (b) the heuristic, (c) "oldest first", (d) model P(long stay), and measure on out-of-fold data the share of picked pets that truly waited 100+ days and the share of all care-days covered.

# %%
real_days = DAYS[y]
def alloc(score, frac=0.2):
    k = int(frac * len(df)); idx = np.argsort(-score)[:k]
    return long_stay[idx].mean(), real_days[idx].sum() / real_days.sum(), long_stay[idx].sum() / long_stay.sum()
rnd = np.mean([alloc(np.random.default_rng(i).random(len(df))) for i in range(50)], axis=0)
exp_days = P["lgb"] @ DAYS
jit = 1e-6*np.random.default_rng(1).random(len(df))
al = pd.DataFrame([("random", *rnd), ("heuristic", *alloc(h)), ("oldest first", *alloc(df.Age.values + jit)),
                   ("B2 logistic", *alloc(P["lr"][:,4])), ("M1 model P(long)", *alloc(p4)), ("M1 expected days", *alloc(exp_days))],
                  columns=["policy","precision_long","share_care_days","recall_long"]).round(3)
print(al.to_string(index=False))
fr = np.linspace(0.05, 0.6, 12)
plt.figure(figsize=(6.5,4))
for nm, sc in [("model", p4), ("heuristic", h), ("oldest first", df.Age.values + jit)]:
    plt.plot(fr*100, [alloc(sc, f)[0] for f in fr], "o-", label=nm)
plt.axhline(long_stay.mean(), ls="--", color="#999", label="random")
plt.xlabel("% of pets the pool can sponsor"); plt.ylabel("share that waited 100+ days"); plt.legend(); plt.title("Who does the money reach?")
plt.tight_layout(); plt.savefig(FIG + "/allocation.png", dpi=130); plt.close()

# %% [markdown]
# ### 5b. How robust is the lift? Pool size, the leaky feature, species and state
# The 20% pool result above is one point. Here: the lift over random at every pool size with rescuer-bootstrap 95% CIs; the same backtest with `rescuer_count` removed (it may count a rescuer's later listings); and whether the allocator over- or under-serves a species or state.

# %%
def prec_at(score, ix, frac):
    k = max(1, int(frac * len(ix))); top = ix[np.argsort(-score[ix])[:k]]
    return long_stay[top].mean()
p_norc = ABL_P["- rescuer_count"][:, 4]
allix = np.arange(len(df)); age_s = df.Age.values + jit
pool_rows = []
for f in [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]:
    L, Lnr = [], []
    for _ in range(200):
        pick = rng.choice(uniq, len(uniq), replace=True); ix = np.concatenate([pos[r] for r in pick]); base = long_stay[ix].mean()
        L.append(prec_at(p4, ix, f) / base); Lnr.append(prec_at(p_norc, ix, f) / base)
    pool_rows.append(dict(pool=f, model=prec_at(p4, allix, f), lift=prec_at(p4, allix, f) / long_stay.mean(), lift_lo=np.percentile(L, 2.5), lift_hi=np.percentile(L, 97.5),
                          no_rescuer_count=prec_at(p_norc, allix, f), lift_nrc_lo=np.percentile(Lnr, 2.5), lift_nrc_hi=np.percentile(Lnr, 97.5),
                          heuristic=prec_at(h, allix, f), oldest_first=prec_at(age_s, allix, f), random=long_stay.mean()))
pool_sens = pd.DataFrame(pool_rows).round(3); print(pool_sens.to_string(index=False))

# %%
STATE_NAMES = {41326: "Selangor", 41401: "Kuala Lumpur", 41327: "Pulau Pinang", 41336: "Johor", 41330: "Perak", 41332: "Negeri Sembilan", 41324: "Melaka", 41325: "Kedah", 41335: "Pahang", 41345: "Sabah", 41342: "Sarawak", 41367: "Kelantan", 41361: "Terengganu", 41415: "Labuan"}
k20 = int(0.2 * len(df)); sel20 = np.zeros(len(df), bool); sel20[np.argsort(-p4)[:k20]] = True
fair = []
groups_fair = [("dogs", df.Type == 1), ("cats", df.Type == 2)] + [(STATE_NAMES.get(s, str(s)), df.State == s) for s in df.State.value_counts().index[:5]]
for nm, m in groups_fair:
    m = np.asarray(m)
    fair.append(dict(group=nm, n=int(m.sum()), long_rate=long_stay[m].mean(), mean_pred=p4[m].mean(), auc=slice_auc(m), ece=ece(long_stay[m], p4[m]),
                     share_of_long_stayers=long_stay[m].sum() / long_stay.sum(), share_of_pool=sel20[m].sum() / k20,
                     pool_precision=long_stay[m & sel20].mean() if (m & sel20).sum() else np.nan, pool_recall=long_stay[m & sel20].sum() / max(1, long_stay[m].sum())))
fair = pd.DataFrame(fair).round(3); print(fair.to_string(index=False))

# %% [markdown]
# **Geographic transfer.** Train on every state except one region (and drop any rescuer who also lists in that region), then score the held-out region. This asks whether a model trained elsewhere would hold up when PetFinder.my turns it on in a new state.

# %%
def geo_cv(test_mask):
    va = np.where(test_mask)[0]; tr = np.where(~test_mask)[0]; tr = tr[~np.isin(groups[tr], np.unique(groups[va]))]
    tfeat_tr = np.zeros(len(tr))
    for itr, iva in GroupKFold(n_splits=4).split(tr, y[tr], groups[tr]): tfeat_tr[iva] = text_oof(tr[itr], tr[iva])
    Xtr = X0.iloc[tr].copy(); Xtr["text_score"] = tfeat_tr
    Xva = X0.iloc[va].copy(); Xva["text_score"] = text_oof(tr, va)
    m = lgb.train(LGB_PARAMS, lgb.Dataset(Xtr, y[tr], categorical_feature=CATS), num_boost_round=N_ROUNDS)
    pv = m.predict(Xva)[:, 4]
    return dict(n_train=len(tr), n_test=len(va), auc_transfer=roc_auc_score(long_stay[va], pv), auc_groupcv=roc_auc_score(long_stay[va], p4[va]),
                mean_pred=pv.mean(), long_rate=long_stay[va].mean(), ece=ece(long_stay[va], pv), precision_at_20=long_stay[va][np.argsort(-pv)[:int(0.2 * len(va))]].mean())
st = df.State.values
geo = pd.DataFrame([dict(held_out=nm, **geo_cv(m)) for nm, m in [("Selangor", st == 41326), ("Kuala Lumpur", st == 41401), ("all other states", ~np.isin(st, [41326, 41401]))]]).round(3)
print(geo.to_string(index=False))

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ps = pool_sens
ax[0].fill_between(ps.pool*100, ps.lift_lo, ps.lift_hi, color="#ff6b4a", alpha=.2); ax[0].plot(ps.pool*100, ps.lift, "o-", color="#ff6b4a", label="model (95% CI)")
ax[0].fill_between(ps.pool*100, ps.lift_nrc_lo, ps.lift_nrc_hi, color="#7b5cff", alpha=.15); ax[0].plot(ps.pool*100, ps.no_rescuer_count/ps.random, "s-", color="#7b5cff", label="model without rescuer_count")
ax[0].plot(ps.pool*100, ps.heuristic/ps.random, "^-", color="#f5a623", label="shelter rule of thumb"); ax[0].plot(ps.pool*100, ps.oldest_first/ps.random, "v-", color="#999", label="oldest first")
ax[0].axhline(1, ls="--", color="#bbb"); ax[0].set_xlabel("% of pets the pool can sponsor"); ax[0].set_ylabel("lift over random"); ax[0].set_title("Lift vs pool size"); ax[0].legend(fontsize=8)
for nm, m, c in [("dogs", df.Type.values == 1, "#3aa6ff"), ("cats", df.Type.values == 2, "#ff6b4a")]:
    mm, oo = [], []
    for a_, b_ in zip(edges[:-1], edges[1:]):
        mk = m & (p4 >= a_) & (p4 < b_)
        if mk.sum() >= 30: mm.append(p4[mk].mean()); oo.append(long_stay[mk].mean())
    ax[1].plot(mm, oo, "o-", color=c, label=nm)
ax[1].plot([0, 1], [0, 1], "--", color="#999"); ax[1].set_xlabel("predicted"); ax[1].set_ylabel("observed"); ax[1].set_title("Reliability by species"); ax[1].legend()
fs = fair.iloc[2:]
ax[2].bar(np.arange(len(fs)) - 0.2, fs.share_of_long_stayers, 0.4, label="share of all long-stayers", color="#cfc6ff")
ax[2].bar(np.arange(len(fs)) + 0.2, fs.share_of_pool, 0.4, label="share of 20% pool", color="#ff6b4a")
ax[2].set_xticks(np.arange(len(fs))); ax[2].set_xticklabels(fs.group, rotation=20, fontsize=8); ax[2].set_title("Does the pool follow need by state?"); ax[2].legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG + "/robustness.png", dpi=120); plt.close()

# %% [markdown]
# ## 6. From probabilities to a funding goal
# Monthly care basis (documented): SPCA Selangor sponsorship of **RM90/month per dog, RM50/month per cat**; its donate page states **RM30 feeds and shelters a rescued pet for a month**. One-off medical gaps use government-clinic prices quoted by PGH Subang Jaya from theSun (2024): core vaccine course 3 x RM40–65 (we use RM150), neutering RM70 dog / RM30 cat.
#
# goal = min(cap, E[days]/30 x monthly_rate) + vaccine_gap + neuter_gap, with cap = 6 months. Because the goal is **computed by the model, not typed by the rescuer**, inflated asks are impossible by design.

# %%
MONTHLY = {1: 90.0, 2: 50.0}; VAX = 150.0; NEUTER = {1: 70.0, 2: 30.0}; CAP_MONTHS = 6
def goal_rm(t, ed, vacc, ster):
    g = min(CAP_MONTHS, ed / 30.0) * MONTHLY[int(t)]
    if vacc == 2: g += VAX
    if ster == 2: g += NEUTER[int(t)]
    return round(g / 5) * 5
goals = np.array([goal_rm(t, e, v, s) for t, e, v, s in zip(df.Type, exp_days, df.Vaccinated, df.Sterilized)])
for d4 in [120, 150, 240]:
    D = DAYS.copy(); D[4] = d4; ed = P["lgb"] @ D
    g = np.array([goal_rm(t, e, v, s) for t, e, v, s in zip(df.Type, ed, df.Vaccinated, df.Sterilized)])
    print("class-4 days=%d: median goal RM%.0f, mean RM%.0f" % (d4, np.median(g), g.mean()))
print(pd.Series(goals).groupby(y).median().rename("median goal by true AdoptionSpeed").to_dict())

# %% [markdown]
# ### 6b. Pilot projection: a brand match pool on a fixed budget (simulated, not observed)
# Draw 200 listings (a plausible 8-week catalogue for two or three shelters). A brand pool of RM5,000 tops pets up to their model-set goal, in policy order, until it runs out. We count the ringgit and the fully covered pets that land on animals who truly waited 100+ days. 500 random catalogues. Goals are the same for every policy, so only the ordering differs.

# %%
def pool_run(score, ix, budget=5000.0):
    order = ix[np.argsort(-score[ix])]; left = budget; to_long = 0.0; full_long = 0; full = 0
    for i in order:
        if left <= 0: break
        g = float(goals[i]); give = min(g, left); left -= give
        if long_stay[i]: to_long += give
        if give >= g: full += 1; full_long += int(long_stay[i])
    return to_long / budget, full_long, full
pr = np.random.default_rng(SEED + 1); sims = {k: [] for k in ["random", "oldest first", "heuristic", "model"]}
for t in range(500):
    ix = pr.choice(len(df), 200, replace=False); rs = pr.random(len(df))
    for nm, sc in [("random", rs), ("oldest first", age_s), ("heuristic", h), ("model", p4)]: sims[nm].append(pool_run(sc, ix))
pilot = pd.DataFrame([dict(policy=k, rm_share_to_long_stayers=np.mean([s[0] for s in v]), long_stayers_fully_covered=np.mean([s[1] for s in v]),
                           pets_fully_covered=np.mean([s[2] for s in v]), p10_long_covered=np.percentile([s[1] for s in v], 10), p90_long_covered=np.percentile([s[1] for s in v], 90)) for k, v in sims.items()]).round(3)
print(pilot.to_string(index=False))

# %% [markdown]
# ## 7. Listing integrity: SimHash near-duplicate descriptions across rescuers
# Ground truth = exact TF-IDF cosine >= 0.9 on descriptions with >= 25 tokens. SimHash (64-bit over word 3-shingles, FNV-1a; the same function runs in the browser) is checked against it.

# %%
MASK64 = (1 << 64) - 1
def fnv1a64(s):
    h = 0xcbf29ce484222325
    for b in s.encode("utf-8"):
        h ^= b; h = (h * 0x100000001b3) & MASK64
    return h
def simhash(text):
    toks = tokens(text)
    if len(toks) < 3: return None
    v = np.zeros(64)
    for g, c in Counter(" ".join(toks[i:i+3]) for i in range(len(toks) - 2)).items():
        hh = fnv1a64(g)
        bits = np.array([(hh >> i) & 1 for i in range(64)])
        v += np.where(bits == 1, c, -c)
    out = 0
    for i in range(64):
        if v[i] > 0: out |= (1 << i)
    return out
ntok = np.array([len(tokens(d)) for d in docs]); elig = np.where(ntok >= 25)[0]
shv = np.array([simhash(docs[i]) for i in elig], dtype=object)
tv = TfidfVectorizer(analyzer=tokens, min_df=1, sublinear_tf=True).fit(docs[elig]); M = tv.transform(docs[elig])
def ham(a, b): return bin(a ^ b).count("1")
pairs_true = set(); near = []
for s0 in range(0, len(elig), 2000):
    Sx = (M[s0:s0+2000] @ M.T).tocoo()
    for a, b, v in zip(Sx.row, Sx.col, Sx.data):
        a2 = s0 + a
        if a2 < b and v >= 0.5:
            near.append((a2, b, v, ham(shv[a2], shv[b])))
            if v >= 0.9: pairs_true.add((a2, b))
# pairs with cosine < 0.5 are assumed not to fall within small Hamming radius; we verify on a random sample
samp = np.random.default_rng(3).integers(0, len(elig), (20000, 2))
far_hits = sum(1 for a, b in samp if a != b and ham(shv[a], shv[b]) <= 10 and (M[a] @ M[b].T).toarray()[0,0] < 0.5)
sim_rows = []
for thr in [3, 6, 10, 14]:
    pred = set((a, b) for a, b, v, hd in near if hd <= thr)
    tp = len(pred & pairs_true)
    sim_rows.append(dict(hamming_le=thr, predicted_pairs=len(pred), precision=round(tp/max(1,len(pred)),3), recall=round(tp/max(1,len(pairs_true)),3)))
print("true near-dup pairs (cos>=0.9):", len(pairs_true), "| random-pair false hits at H<=10 with cos<0.5:", far_hits, "/ 20000")
print(pd.DataFrame(sim_rows).to_string(index=False))
cross = [(elig[a], elig[b]) for a, b in pairs_true if groups[elig[a]] != groups[elig[b]]]
print("near-duplicate pairs posted by DIFFERENT rescuers:", len(cross), "| listings involved:", len(set([a for a,b in cross]+[b for a,b in cross])))
for a, b in cross[:3]:
    print("---", df.PetID[a], "vs", df.PetID[b]); print(" A:", docs[a][:140]); print(" B:", docs[b][:140])

# %% [markdown]
# ## 8. Unit economics per 1,000 active users / month
# *Active user* = someone who opens PawBridge and views at least one matched pet in the month.
# Costs: static hosting (GitHub Pages / Cloudflare Pages free tiers), **client-side inference = RM0**, payment fees (Stripe Malaysia published rate: 3% + RM1.00 per domestic card payment).
# Conversion: M+R Benchmarks 2024 main donation page conversion 12% overall (10% mobile). We assume only a fraction of active users reach that page.

# %%
PAGE_MB = float(os.environ.get("PB_PAGE_MB", "1.2"))
scen = []
for nm, reach, conv, gift in [("low", 0.08, 0.10, 30), ("base", 0.15, 0.12, 40), ("high", 0.25, 0.14, 50)]:
    donors = 1000 * reach * conv; gross = donors * gift; fees = donors * (0.03 * gift + 1.0)
    bandwidth_gb = 1000 * 4 * PAGE_MB / 1024
    scen.append(dict(scenario=nm, reach_checkout=reach, page_conversion=conv, avg_gift_rm=gift, donors=round(donors,1), gross_rm=round(gross), payment_fees_rm=round(fees,1), hosting_rm=0.0, inference_rm=0.0, bandwidth_gb=round(bandwidth_gb,2), net_to_shelters_rm=round(gross-fees), cost_share=round(fees/gross,3)))
econ = pd.DataFrame(scen); print(econ.to_string(index=False))

# %% [markdown]
# ## 9. Train the deployment model on all rows and export it for the browser
# The browser evaluates the exact same trees (a parity test in the repo compares JS vs. Python on 1,000 rows).

# %%
tfeat_all = np.zeros(len(df))
for tr, va in FOLDS: tfeat_all[va] = text_oof(tr, va)
v_all = make_tfidf(); Xt_all = v_all.fit_transform(docs)
lr_text = LogisticRegression(C=1.0, max_iter=2000).fit(Xt_all, long_stay)
Xall = X0.copy(); Xall["text_score"] = tfeat_all
final = lgb.train(LGB_PARAMS, lgb.Dataset(Xall, y, categorical_feature=CATS), num_boost_round=N_ROUNDS)
imp = pd.Series(final.feature_importance("gain"), index=Xall.columns).sort_values(ascending=False)
print((imp / imp.sum()).round(3).head(15).to_dict())
dump = final.dump_model()
def compact(node):
    if "leaf_value" in node: return round(node["leaf_value"], 7)
    dt = node["decision_type"]; thr = node["threshold"]
    if dt == "==": thr = [int(x) for x in str(thr).split("||")]
    return [node["split_feature"], dt, thr, 1 if node.get("default_left") else 0, node.get("missing_type","None"), compact(node["left_child"]), compact(node["right_child"])]
model_js = dict(features=list(Xall.columns), num_class=5, trees=[compact(t["tree_structure"]) for t in dump["tree_info"]], days=DAYS.tolist())
inv = sorted(v_all.vocabulary_.items(), key=lambda kv: kv[1])
text_js = dict(vocab=[w for w, _ in inv], idf=[round(float(x), 6) for x in v_all.idf_], coef=[round(float(x), 6) for x in lr_text.coef_[0]], intercept=float(lr_text.intercept_[0]))
os.makedirs(OUT + "/model", exist_ok=True)
json.dump(model_js, open(OUT + "/model/longstay_lgbm.json", "w"), separators=(",", ":"))
json.dump(text_js, open(OUT + "/model/text_lr.json", "w"), separators=(",", ":"))
final.save_model(OUT + "/model/longstay_lgbm.txt")
fx = X0.sample(1000, random_state=SEED).copy()
fx_text = lr_text.decision_function(v_all.transform(docs[fx.index]))
fxX = fx.copy(); fxX["text_score"] = fx_text
raw_cols = ["Type","Name","Age","Breed1","Breed2","Gender","Color1","Color2","Color3","MaturitySize","FurLength","Vaccinated","Dewormed","Sterilized","Health","Quantity","Fee","State","VideoAmt","Description","PhotoAmt"]
raw = df.loc[fx.index, raw_cols].copy(); raw["rescuer_count"] = X0.loc[fx.index, "rescuer_count"]
raw = raw.astype(object).where(pd.notna(raw), None)
fixtures = dict(raw=raw.to_dict("records"), columns=list(fxX.columns), rows=fxX.values.round(6).tolist(), desc=[str(d) for d in docs[fx.index]], text_score=fx_text.round(6).tolist(), pred=final.predict(fxX).round(7).tolist(),
                simhash=[(format(simhash(str(d)), "016x") if simhash(str(d)) is not None else None) for d in docs[fx.index][:200]])
json.dump(fixtures, open(OUT + "/model/parity_fixtures.json", "w"))
print("model JSON KB:", round(os.path.getsize(OUT + "/model/longstay_lgbm.json")/1024), "| text JSON KB:", round(os.path.getsize(OUT + "/model/text_lr.json")/1024))
# corpus SimHash index for the in-browser integrity check
corpus = [[df.PetID[i], format(int(shv[j]), "016x"), df.RescuerID[i][:6]] for j, i in enumerate(elig)]
json.dump(corpus, open(OUT + "/model/simhash_index.json", "w"), separators=(",", ":"))

# %%
metrics = dict(results=res.reset_index().to_dict("records"), ece_long=float(ece(long_stay, p4)), auc_ci=ci_auc.tolist(), auc_ci_b2=ci_auc_lr.tolist(), auc_delta_ci=ci_dauc.tolist(),
               leakage=leak.to_dict("records"), ablation=abl.to_dict("records"), slices=sl.to_dict("records"), allocation=al.to_dict("records"), simhash=sim_rows, near_dup_true_pairs=len(pairs_true), cross_rescuer_pairs=len(cross),
               econ=econ.to_dict("records"), base_rate=float(long_stay.mean()), n=int(len(df)), n_rescuers=int(df.RescuerID.nunique()), calibration=dict(mid=mids, obs=obs, n=cnt),
               importance=(imp/imp.sum()).round(4).head(15).to_dict(), goal_median=float(np.median(goals)),
               pool_sensitivity=pool_sens.to_dict("records"), fairness=fair.to_dict("records"), geo_transfer=geo.to_dict("records"), pilot_sim=pilot.to_dict("records"))
def _clean(o):
    if isinstance(o, dict): return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer): return int(o)
    return o
json.dump(_clean(metrics), open(OUT + "/metrics.json", "w"), indent=1, allow_nan=False)
oof = df[["PetID","Type","Age","AdoptionSpeed"]].assign(**{f"p{k}": P["lgb"][:,k].round(4) for k in range(5)}, p_long=p4.round(4), exp_days=exp_days.round(1), goal_rm=goals)
oof.to_csv(OUT + "/oof_predictions.csv", index=False)
print("saved", OUT)
