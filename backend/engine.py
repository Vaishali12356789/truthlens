import heapq
import re
from typing import Dict, List, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# 1. UNIT 3 & 4: Train lightweight Naive Bayes + TF-IDF baseline on sample rumors/news
TRAIN_TEXTS = [
    "BREAKING shocking viral forward 100 percent guaranteed free money share now urgent",
    "Forwarded many times secret trick exposed government hiding truth click immediately",
    "Miracle cure overnight weight loss doctors shocked viral claim share fast",
    "Alert fake message circulating about bank account freeze do not share OTP",
    "Official press release confirms new metro phase timeline after safety inspection",
    "Ministry of Health published annual vaccination coverage report with district data",
    "Reserve Bank monetary policy committee released quarterly inflation projection",
    "University announced semester exam timetable on official portal after academic review",
]
TRAIN_LABELS = [1, 1, 1, 1, 0, 0, 0, 0]  # 1 = high rumor/clickbait signal, 0 = normal report signal

VECTORIZER = TfidfVectorizer(stop_words="english")
X_TRAIN = VECTORIZER.fit_transform(TRAIN_TEXTS)
NB_MODEL = MultinomialNB(alpha=0.5)
NB_MODEL.fit(X_TRAIN, TRAIN_LABELS)

# 2. UNIT 2 & 3: Knowledge Base as Frames (Slots: id, entity, claim_topic, status, fact_text, links)
FACT_FRAMES: List[Dict[str, Any]] = [
    {
        "id": "F1",
        "entity": "RBI",
        "topic": "currency note ban",
        "status": "debunked",
        "fact_text": "No new ban on existing banknotes was announced by RBI.",
        "links": ["F2", "F3"],
    },
    {
        "id": "F2",
        "entity": "BANKING",
        "topic": "account freeze alert",
        "status": "debunked",
        "fact_text": "Banks do not ask customers to click links or share PIN/OTP to prevent account freeze.",
        "links": ["F1", "F4"],
    },
    {
        "id": "F3",
        "entity": "GOVERNMENT",
        "topic": "free cash scheme",
        "status": "debunked",
        "fact_text": "Viral social media links promising instant cash transfers are fraudulent.",
        "links": ["F1", "F2"],
    },
    {
        "id": "F4",
        "entity": "HEALTH",
        "topic": "miracle cure",
        "status": "debunked",
        "fact_text": "Unverified home remedies claiming instant cure for chronic illness lack clinical proof.",
        "links": ["F2"],
    },
]

CLICKBAIT_WORDS = {
    "breaking", "shocking", "urgent", "forward", "forwarded", "viral",
    "secret", "exposed", "100%", "guaranteed", "free", "click", "immediately"
}

def extract_frame(headline: str, source_verified: bool, forward_count: int) -> Dict[str, Any]:
    """Unit 3 & 4: NLP tokenization, clickbait feature extraction, and Frame construction."""
    tokens = re.findall(r"[a-zA-Z0-9%]+", headline.lower())
    clickbait_hits = [w for w in tokens if w in CLICKBAIT_WORDS]
    return {
        "headline": headline.strip(),
        "tokens": tokens,
        "clickbait_hits": clickbait_hits,
        "source_verified": source_verified,
        "forward_count": max(0, forward_count),
    }

def bayes_posterior_fake(frame: Dict[str, Any]) -> float:
    """Unit 3: Bayes' theorem posterior probability combining NB model and evidence likelihood."""
    vec = VECTORIZER.transform([frame["headline"]])
    nb_prob = float(NB_MODEL.predict_proba(vec)[0][1])

    # Likelihood adjustment from structural rumor evidence
    evidence_boost = 0.0
    if len(frame["clickbait_hits"]) >= 2:
        evidence_boost += 0.12
    if not frame["source_verified"]:
        evidence_boost += 0.10
    if frame["forward_count"] >= 5:
        evidence_boost += 0.10

    prior = min(0.95, max(0.05, nb_prob + evidence_boost))
    # Bayes update: P(Fake | HighClickbait) vs P(Fake | LowClickbait)
    likelihood_fake = 0.80 if len(frame["clickbait_hits"]) >= 1 else 0.25
    likelihood_real = 0.20 if len(frame["clickbait_hits"]) >= 1 else 0.75

    numerator = likelihood_fake * prior
    denominator = numerator + (likelihood_real * (1.0 - prior))
    return round(numerator / denominator, 4)

def a_star_closest_fact(frame: Dict[str, Any]) -> Dict[str, Any]:
    """Unit 1: A* search over FACT_FRAMES graph using heuristic h(n) = 1 - token_overlap."""
    token_set = set(frame["tokens"])
    frame_map = {f["id"]: f for f in FACT_FRAMES}

    def heuristic(fact: Dict[str, Any]) -> float:
        fact_tokens = set(re.findall(r"[a-zA-Z0-9]+", (fact["entity"] + " " + fact["topic"] + " " + fact["fact_text"]).lower()))
        if not token_set or not fact_tokens:
            return 1.0
        overlap = len(token_set.intersection(fact_tokens)) / len(token_set.union(fact_tokens))
        return round(1.0 - overlap, 4)

    # Start from frame with lowest initial heuristic
    start_id = min(FACT_FRAMES, key=heuristic)["id"]
    frontier = [(heuristic(frame_map[start_id]), 0.0, start_id, [start_id])]
    best_g = {start_id: 0.0}

    while frontier:
        _, g_cost, current_id, path = heapq.heappop(frontier)
        current_fact = frame_map[current_id]
        h_val = heuristic(current_fact)

        if h_val <= 0.75 or not current_fact["links"]:
            return {
                "matched_frame": current_fact,
                "path": path,
                "path_cost_g": round(g_cost, 2),
                "heuristic_h": h_val,
            }

        for nxt_id in current_fact["links"]:
            nxt_g = g_cost + 1.0
            if nxt_id not in best_g or nxt_g < best_g[nxt_id]:
                best_g[nxt_id] = nxt_g
                f_score = nxt_g + heuristic(frame_map[nxt_id])
                heapq.heappush(frontier, (f_score, nxt_g, nxt_id, path + [nxt_id]))

    best_fact = frame_map[start_id]
    return {
        "matched_frame": best_fact,
        "path": [start_id],
        "path_cost_g": 0.0,
        "heuristic_h": heuristic(best_fact),
    }

def run_expert_system(frame: Dict[str, Any], bayes_prob: float, matched_fact: Dict[str, Any]) -> Dict[str, Any]:
    """Unit 2 & 5: Forward chaining rules + backward chaining explanation trace."""
    fired_rules: List[Dict[str, str]] = []
    facts_derived = {
        "high_prob": bayes_prob >= 0.65,
        "moderate_prob": 0.45 <= bayes_prob < 0.65,
        "unverified_source": not frame["source_verified"],
        "high_forwards": frame["forward_count"] >= 5,
        "clickbait_present": len(frame["clickbait_hits"]) >= 1,
        "contradicts_kb": matched_fact["status"] == "debunked" and matched_fact["entity"].lower() in frame["tokens"],
    }

    # Forward chaining production rules
    if facts_derived["contradicts_kb"] and facts_derived["unverified_source"]:
        fired_rules.append({
            "rule": "R1",
            "condition": "IF contradicts_debunked_kb AND unverified_source",
            "conclusion": "high_risk_rumor",
        })

    if facts_derived["high_prob"] and (facts_derived["unverified_source"] or facts_derived["high_forwards"]):
        fired_rules.append({
            "rule": "R2",
            "condition": "IF bayes_prob >= 0.65 AND (unverified_source OR high_forwards)",
            "conclusion": "likely_fake_news",
        })

    if facts_derived["clickbait_present"] and facts_derived["high_forwards"]:
        fired_rules.append({
            "rule": "R3",
            "condition": "IF clickbait_keywords_present AND forward_count >= 5",
            "conclusion": "viral_sensation_signal",
        })

    if facts_derived["moderate_prob"] or (facts_derived["clickbait_present"] and not facts_derived["unverified_source"]):
        fired_rules.append({
            "rule": "R4",
            "condition": "IF moderate_prob OR clickbait_with_verified_source",
            "conclusion": "needs_verification",
        })

    # Decide final verdict
    conclusions = {r["conclusion"] for r in fired_rules}
    if "likely_fake_news" in conclusions or "high_risk_rumor" in conclusions:
        verdict = "FAKE / RUMOR"
    elif "needs_verification" in conclusions or "viral_sensation_signal" in conclusions:
        verdict = "SUSPICIOUS"
    else:
        verdict = "LOW RISK / LIKELY REAL"

    # Backward chaining from verdict to supporting rules
    backward_trace = [
        f"{r['rule']} ({r['condition']}) -> {r['conclusion']}"
        for r in fired_rules
    ]
    if not backward_trace:
        backward_trace.append("No high-risk rumor rules triggered; baseline evidence remains low.")

    return {
        "verdict": verdict,
        "fired_rules": fired_rules,
        "backward_trace": backward_trace,
    }

def analyze_news(headline: str, source_verified: bool = False, forward_count: int = 1) -> Dict[str, Any]:
    frame = extract_frame(headline, source_verified, forward_count)
    prob = bayes_posterior_fake(frame)
    search_res = a_star_closest_fact(frame)
    es_res = run_expert_system(frame, prob, search_res["matched_frame"])

    credibility_score = round((1.0 - prob) * 100, 1)
    return {
        "verdict": es_res["verdict"],
        "credibility_score": credibility_score,
        "fake_probability": round(prob * 100, 1),
        "frame": {
            "clickbait_hits": frame["clickbait_hits"],
            "source_verified": frame["source_verified"],
            "forward_count": frame["forward_count"],
        },
        "a_star_search": search_res,
        "fired_rules": es_res["fired_rules"],
        "backward_trace": es_res["backward_trace"],
    }