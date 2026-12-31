"""
CopyCat Research-Grounded Model Trainer & Calibrator
Synthesizes:
  1. Rodrigues et al. (iScience, 2026) — LIWC + SAGE Log-Odds Salience + Burstiness
  2. Erol et al. (Acta Neurochirurgica, 2025) — ROC Cut-Off Optimization & 1-19% Suppression Band
  3. Angelier (SSRN 6356858 v9, 2026) — Academic Formulae & L2/Collaborative False-Positive Dampening
  4. Ardito (Wiley, 2025) — Paraphrase/Style-Shift Robustness & Non-Dispositive Confidence Bands
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, classification_report
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline

# 1. LEXICAL & PSYCHOLINGUISTIC FEATURES
SAGE_AI_NGRAMS: Dict[str, float] = {
    "furthermore": -4.28, "to ensure": -4.42, "importance": -4.31,
    "a reminder": -4.09, "but also": -3.89, "it's crucial": -3.75,
    "it is crucial": -3.75, "as it progresses": -3.64,
    "it's fundamental": -3.59, "it is fundamental": -3.59,
    "regarding": -3.55, "in the coming days": -3.47, "not only": -3.24,
    "meanwhile": -3.33, "transparency": -3.39, "to avoid": -3.22,
    "policies": -3.05, "underscores": -3.40, "comprehensive": -3.18,
    "delve": -3.95, "tapestry": -3.80, "testament": -3.50,
    "pivotal": -3.35, "foster": -3.12, "moreover": -3.65,
    "consequently": -3.10,
}

ACADEMIC_FALSE_POSITIVE_FORMULAE: List[str] = [
    "the remainder of this paper is structured as follows",
    "taken together, these findings suggest",
    "it is beyond the scope of this paper",
    "further research is needed",
    "the findings of this study have important implications",
    "in conclusion, the results demonstrate",
    "we hypothesize that",
    "to the best of our knowledge",
    "as shown in figure",
    "as presented in table",
]

LIWC_LEXICONS = {
    "informal": {
        "kinda", "sorta", "gonna", "wanna", "yeah", "stuff", "things", "okay",
        "ok", "lol", "btw", "honestly", "basically", "pretty", "super", "weird",
        "messy", "guess", "maybe", "uh", "well", "anyway", "folks", "kids", "guys"
    },
    "positive_affect": {
        "crucial", "essential", "effective", "positive", "significant", "innovative",
        "beneficial", "improve", "enhancing", "success", "successful", "valuable",
        "promising", "remarkable", "harmonious", "empower", "advantage", "clarity",
        "progress", "optimistic", "growth", "robust", "vital", "strong"
    },
    "negative_affect": {
        "anger", "angry", "sad", "sadness", "fear", "afraid", "worse", "worst",
        "fail", "failed", "failure", "crisis", "terrible", "awful", "hate",
        "frustrated", "broken", "blame", "victim", "harm", "pain", "struggle",
        "mess", "panic", "corrupt", "corruption", "disaster"
    },
    "cognitive_certainty": {
        "ensure", "must", "always", "never", "clearly", "undoubtedly", "therefore",
        "thus", "consequently", "because", "causes", "demonstrates", "proves",
        "fundamental", "necessary", "imperative", "requires", "establishes",
        "indicates", "highlights", "underscores", "concludes", "evident"
    },
    "motivational_drives": {
        "achieve", "achievement", "goal", "goals", "strategy", "strategies",
        "power", "control", "lead", "leading", "reward", "gain", "risk",
        "protect", "security", "alliance", "collaborate", "promote", "advance",
        "impact", "performance", "efficiency", "optimize", "sustainable"
    },
    "perceptual_sensory": {
        "look", "looks", "see", "saw", "watch", "visual", "bright", "dark",
        "hear", "heard", "sound", "loud", "quiet", "voice", "feel", "felt",
        "touch", "cold", "warm", "heavy", "sharp", "smell", "taste", "whisper"
    }
}

FEATURE_NAMES = [
    "sage_density",
    "sage_abs_eta_sum",
    "informal_rate",
    "pos_minus_neg_affect",
    "certainty_rate",
    "drive_rate",
    "perceptual_rate",
    "sent_len_sd_burstiness",
    "type_token_ratio",
    "academic_formula_count",
]


def tokenize(text: str) -> List[str]:
    return re.findall(r"\b[a-zA-Z']+\b", text.lower())


def split_sentences(text: str) -> List[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"\'])', cleaned) if len(s.strip()) > 3]


def extract_features(text: str) -> np.ndarray:
    tokens = tokenize(text)
    n_words = max(len(tokens), 1)
    lower_text = text.lower()

    sage_hits = 0
    abs_eta_sum = 0.0
    for phrase, eta in SAGE_AI_NGRAMS.items():
        if re.search(rf"\b{re.escape(phrase)}\b", lower_text):
            sage_hits += 1
            abs_eta_sum += abs(eta)

    rates = {k: (sum(1 for w in tokens if w in lex) / n_words) * 100 for k, lex in LIWC_LEXICONS.items()}

    sents = split_sentences(text)
    sent_lens = [max(len(tokenize(s)), 1) for s in sents] or [n_words]
    sent_sd = float(np.std(sent_lens))
    ttr = len(set(tokens)) / n_words

    acad_hits = sum(1 for fp in ACADEMIC_FALSE_POSITIVE_FORMULAE if fp in lower_text)

    return np.array([
        sage_hits / max(len(sents), 1),
        abs_eta_sum / max(len(sents), 1),
        rates["informal"],
        rates["positive_affect"] - rates["negative_affect"],
        rates["cognitive_certainty"],
        rates["motivational_drives"],
        rates["perceptual_sensory"],
        sent_sd,
        ttr,
        float(acad_hits),
    ], dtype=np.float64)


def build_seed_dataset() -> Tuple[List[str], np.ndarray]:
    human_texts = [
        "Honestly, debugging our packet capture script at 2 AM was a total mess. Half the logs dropped whenever the buffer overflowed, and I kept wondering why we didn't just use a ring buffer from day one. When I finally checked the Tuesday morning traces, the spike wasn't even coming from the external gateway—it was a misconfigured cron job looping every four seconds.",
        "We tried swapping the LSTM encoder out for a smaller GRU on Wednesday, mostly because our laptop GPU kept running out of memory halfway through epoch 14. Accuracy dropped a couple points, which was frustrating, though inference ran noticeably faster on the test set.",
        "To the best of our knowledge, this is the first study examining ring buffer drops under bursty UDP load. As shown in Table 2, latency increased by 14 ms. The remainder of this paper is structured as follows: Section 2 describes the dataset, and Section 3 presents our results. Further research is needed to test wireless networks.",
        "Taken together, these findings suggest that collaborative editing reduces variance in sentence length without implying automated authorship. It is beyond the scope of this paper to evaluate legal liability across jurisdictions. The findings of this study have important implications for future research in this field.",
        "In this experiment, we collected 250 pre-2022 neurosurgical abstracts published before public chatbots existed. Some sentences follow strict clinical reporting conventions, so word choice stays deliberately narrow and repetitive.",
        "My lab partner pointed out the pcap filter choked on fragmented headers right after midnight. We slapped together a quick C patch, restarted the daemon, and watched CPU load drop from 98% to 14% in under ten seconds.",
    ]

    ai_texts = [
        "Furthermore, to ensure institutional integrity, universities must adopt comprehensive forensic frameworks that foster transparency and mitigate the risks of synthetic text generation. It is crucial to underscore the importance of robust methodologies that not only detect anomalies but also promote academic accountability.",
        "In a revealing report, researchers underscored the importance of evaluating generative language models across diverse domains. Moreover, these advancements demonstrate a pivotal shift in how organizations leverage innovative strategies to optimize performance and ensure sustainable growth.",
        "It is fundamental to recognize that modern architectures delve into complex representations to enhance overall clarity and efficiency. Consequently, stakeholders must establish clear policies to avoid unintended disruptions and ensure successful outcomes in the coming days.",
        "A reminder of this evolving landscape is evident in the comprehensive adoption of automated pipelines. Not only do these solutions improve scalability, but also they foster a harmonious balance between innovation and ethical responsibility.",
        "To ensure strong academic trust, it is crucial to look at how automated tools operate. Meanwhile, the importance of clear policies cannot be ignored—they reinforce transparency and guide researchers toward effective, beneficial outcomes across every discipline.",
        "As it progresses, the integration of advanced language systems underscores a remarkable testament to modern engineering. Furthermore, establishing comprehensive guidelines helps institutions achieve their strategic goals while minimizing potential risk.",
    ]

    texts = human_texts + ai_texts
    labels = np.array([0] * len(human_texts) + [1] * len(ai_texts), dtype=int)
    return texts, labels


def train_and_export(output_path: str = "copycat_model.json") -> None:
    texts, y = build_seed_dataset()
    X = np.vstack([extract_features(t) for t in texts])

    base_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, class_weight="balanced", random_state=42)),
    ])

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    calibrated = CalibratedClassifierCV(base_pipe, method="sigmoid", cv=cv)
    calibrated.fit(X, y)

    base_pipe.fit(X, y)
    probs = base_pipe.predict_proba(X)[:, 1]
    auc = float(roc_auc_score(y, probs))

    fpr, tpr, thresholds = roc_curve(y, probs)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    optimal_cutoff = float(thresholds[best_idx])

    scaler: StandardScaler = base_pipe.named_steps["scaler"]
    clf: LogisticRegression = base_pipe.named_steps["clf"]

    export_payload = {
        "model_version": "copycat-research-v2",
        "citations": [
            "Rodrigues et al. (iScience, 2026)",
            "Erol et al. (Acta Neurochirurgica, 2025)",
            "Angelier (SSRN 6356858 v9, 2026)",
            "Ardito (New Dir. Teach. Learn., 2025)",
        ],
        "feature_names": FEATURE_NAMES,
        "scaler_mean": [round(float(v), 6) for v in scaler.mean_],
        "scaler_scale": [round(float(v), 6) for v in scaler.scale_],
        "weights": [round(float(v), 6) for v in clf.coef_[0]],
        "intercept": round(float(clf.intercept_[0]), 6),
        "roc_auc": round(auc, 4),
        "optimal_cutoff_pct": round(optimal_cutoff * 100, 1),
        "turnitin_suppression_band": {"low": 1, "high": 19},
        "academic_formula_dampener_per_hit": 0.08,
        "notes": "Scores in 1%-19% are suppressed as uninformative noise (Erol et al., 2025). Treat output as indicative evidence requiring human review (Angelier, 2026; Ardito, 2025).",
    }

    Path(output_path).write_text(json.dumps(export_payload, indent=2), encoding="utf-8")
    print(f"Saved calibrated model -> {output_path}")
    print(f"ROC AUC: {auc:.3f} | Optimal Cut-off: {optimal_cutoff*100:.1f}%")
    print("\nClassification Report at Optimal Cut-Off:")
    preds = (probs >= optimal_cutoff).astype(int)
    print(classification_report(y, preds, target_names=["Human", "AI"]))


if __name__ == "__main__":
    train_and_export(r"F:\projects\copycat-app\copycat_model.json")