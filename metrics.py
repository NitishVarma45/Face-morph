"""
Morph attack detection metrics (ISO/IEC 30107-3 style).

Convention: label 1 = morph (attack), 0 = bona fide.  score = P(morph), higher = more morph-like.
A sample is called "morph" when score >= threshold.

    APCER = share of morphs wrongly accepted as bona fide     (attack  -> bona fide)
    BPCER = share of bona fide wrongly flagged as morph       (bona fide -> attack)
    D-EER = error rate where APCER == BPCER  (threshold-free summary)
    BPCER@APCER=x = BPCER when the threshold is set so APCER <= x  (x = 10%, 5%, 1%)

IMPORTANT for the paper: pick the threshold on VALIDATION data only, then apply that fixed
threshold to the test set (evaluate(..., thr=val_thr)). Never tune on the test set.
"""
import numpy as np
from sklearn.metrics import roc_curve


def _roc(scores, labels):
    fpr, tpr, thr = roc_curve(labels, scores)       # positive = morph
    return fpr, 1.0 - tpr, thr                      # fpr = BPCER, fnr = APCER


def deer(scores, labels):
    """Returns (D-EER, threshold at EER)."""
    bpcer, apcer, thr = _roc(scores, labels)
    fin = np.isfinite(thr)                      # roc_curve's first point has thr=inf; never use it
    bpcer, apcer, thr = bpcer[fin], apcer[fin], thr[fin]
    i = int(np.argmin(np.abs(apcer - bpcer)))
    return float((apcer[i] + bpcer[i]) / 2), float(thr[i])


def bpcer_at_apcer(scores, labels, target):
    bpcer, apcer, _ = _roc(scores, labels)
    ok = apcer <= target
    return float(bpcer[ok].min()) if ok.any() else 1.0


def errors_at(scores, labels, thr):
    pred_morph = scores >= thr
    is_morph = labels == 1
    apcer = float((~pred_morph[is_morph]).mean()) if is_morph.any() else float("nan")
    bpcer = float(pred_morph[~is_morph].mean()) if (~is_morph).any() else float("nan")
    return apcer, bpcer


def evaluate(scores, labels, attacks=None, thr=None):
    """
    scores, labels, attacks: 1-D numpy arrays (attacks holds names; bona fide = 'bonafide').
    thr=None  -> threshold = this set's own D-EER threshold (use for VALIDATION).
    thr=float -> fixed threshold from validation (use for TEST sets).
    """
    scores, labels = np.asarray(scores, dtype=np.float64), np.asarray(labels)
    eer, eer_thr = deer(scores, labels)
    t = eer_thr if thr is None else float(thr)
    apcer, bpcer = errors_at(scores, labels, t)
    out = {
        "deer": eer, "eer_thr": eer_thr, "thr_used": t,
        "apcer": apcer, "bpcer": bpcer,
        "bpcer@apcer10": bpcer_at_apcer(scores, labels, 0.10),
        "bpcer@apcer5": bpcer_at_apcer(scores, labels, 0.05),
        "bpcer@apcer1": bpcer_at_apcer(scores, labels, 0.01),
        "n_bonafide": int((labels == 0).sum()), "n_morph": int((labels == 1).sum()),
        "per_attack": {},
    }
    if attacks is not None:
        attacks = np.asarray(attacks)
        bona = labels == 0
        for a in sorted(set(attacks[labels == 1])):
            m = bona | (attacks == a)
            a_eer, _ = deer(scores[m], labels[m])
            a_apcer, _ = errors_at(scores[m], labels[m], t)
            out["per_attack"][str(a)] = {"deer": a_eer, "apcer": a_apcer, "n": int((attacks == a).sum())}
    return out


def fmt(res):
    s = (f"D-EER {res['deer']*100:5.2f}% | APCER {res['apcer']*100:5.2f}% BPCER {res['bpcer']*100:5.2f}% "
         f"@thr={res['thr_used']:.3f} | BPCER@APCER10 {res['bpcer@apcer10']*100:5.2f}%")
    for a, r in res["per_attack"].items():
        s += f"\n      {a:18s} D-EER {r['deer']*100:5.2f}%  APCER@thr {r['apcer']*100:5.2f}%  (n={r['n']})"
    return s
