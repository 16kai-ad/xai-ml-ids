import hashlib
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import torch
from cachetools import TTLCache
from fastapi import FastAPI
from scipy.sparse import hstack
from transformers import AutoModel, AutoTokenizer

from schemas import FactorItem, IncomingEvent, PredictionResponse

# ==============================================================================
# 1. CONFIGURATION & IN-MEMORY TTL CACHE
# ==============================================================================
MODELS_DIR = Path(os.getenv("MODELS_DIR", "models"))
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "300"))
CACHE_MAX_SIZE = int(os.getenv("CACHE_MAX_SIZE", "50000"))

prediction_cache: TTLCache = TTLCache(maxsize=CACHE_MAX_SIZE, ttl=CACHE_TTL_SECONDS)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MBERT_MODEL_NAME = "bert-base-multilingual-cased"

print(f"[ML-Worker] Starting up on device={DEVICE} | Cache TTL={CACHE_TTL_SECONDS}s (max={CACHE_MAX_SIZE})")

# ==============================================================================
# 2. MODEL & mBERT INITIALIZATION
# ==============================================================================
linux_bundle = joblib.load(MODELS_DIR / "linux_bundle.pkl")
windows_bundle = joblib.load(MODELS_DIR / "windows_bundle.pkl")
network_bundle = joblib.load(MODELS_DIR / "network_bundle.pkl")

tokenizer = AutoTokenizer.from_pretrained(MBERT_MODEL_NAME)
mbert = AutoModel.from_pretrained(MBERT_MODEL_NAME).to(DEVICE)
mbert.eval()

print("[ML-Worker] All 3 bundles (linux, windows, network) & mBERT loaded successfully.")


# ==============================================================================
# 3. PREPROCESSING & XAI HELPERS
# ==============================================================================
def _compute_severity(is_attack: bool, confidence: float, attack_type: str) -> str:
    if not is_attack or attack_type == "normal":
        return "info"
    if confidence >= 0.92 or any(k in attack_type.lower() for k in ("ddos", "lsass", "ransom", "cred", "rce", "injection", "priv", "lolbin")):
        return "critical"
    if confidence >= 0.75:
        return "high"
    if confidence >= 0.50:
        return "medium"
    return "low"


@torch.no_grad()
def _get_mbert_embedding(text: str, bundle: Dict[str, Any]) -> np.ndarray:
    tpl_cache = bundle.get("tpl_to_emb") or {}
    if text in tpl_cache:
        return np.asarray(tpl_cache[text], dtype=np.float32).reshape(1, -1)

    encoded = tokenizer(
        [text],
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    ).to(DEVICE)
    out = mbert(**encoded)
    mask = encoded["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
    pooled = torch.sum(out.last_hidden_state * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
    return pooled.cpu().numpy().astype(np.float32)


def _compute_lexical_and_xai(
    text: str, bundle: Dict[str, Any], max_items: int = 4
) -> Tuple[float, List[str], List[FactorItem]]:
    """Computes TF-IDF char/word lexical score via token_explainer (SGDClassifier) and extracts XAI factors."""
    char_vec = bundle.get("char_vectorizer")
    word_vec = bundle.get("word_vectorizer")
    explainer = bundle.get("token_explainer")

    lexical_score = 0.5
    factors: List[FactorItem] = []

    if char_vec is not None and word_vec is not None and explainer is not None:
        X_char = char_vec.transform([text])
        X_word = word_vec.transform([text])
        X_tfidf = hstack([X_char, X_word]).tocsr()

        if hasattr(explainer, "predict_proba"):
            lexical_score = float(explainer.predict_proba(X_tfidf)[0, 1])
        else:
            decision = float(explainer.decision_function(X_tfidf)[0])
            lexical_score = float(1.0 / (1.0 + np.exp(-np.clip(decision, -20.0, 20.0))))

        if hasattr(explainer, "coef_"):
            n_char = len(char_vec.get_feature_names_out())
            word_names = word_vec.get_feature_names_out()
            word_coefs = explainer.coef_[0][n_char:]
            nz_word = X_word.nonzero()[1]
            scored = []
            for idx in nz_word:
                contrib = float(X_word[0, idx] * word_coefs[idx])
                if contrib > 0:
                    scored.append((word_names[idx], contrib))
            scored.sort(key=lambda x: x[1], reverse=True)
            for tok, weight in scored[:3]:
                factors.append(FactorItem(feature=f"Token: '{tok}'", impact=round(min(weight, 0.99), 4)))

    suspicious_patterns = re.findall(
        r"(?i)(powershell|cmd\.exe|certutil|mshta|rundll32|regsvr32|bitsadmin|mimikatz|lsass|"
        r"-enc\b|-encodedcommand|base64|wget|curl|chmod\s+\+x|/etc/shadow|/etc/passwd|"
        r"sudo|nc\s+-e|bash\s+-i|union\s+select|\.\./\.\./|failed\s+password)",
        text,
    )
    highlights = list(dict.fromkeys([m if isinstance(m, str) else m[0] for m in suspicious_patterns]))[:max_items]

    if not factors:
        factors.append(FactorItem(feature="Lexical TF-IDF Score", impact=round(lexical_score, 4)))

    return lexical_score, highlights, factors


def _build_linux_features(full_text: str, template_text: str, bundle: Dict[str, Any]) -> Tuple[np.ndarray, List[str], List[FactorItem]]:
    lead_match = re.match(r"^[^A-Za-z0-9\s]+", full_text)
    has_leading_symbols = 1.0 if lead_match else 0.0
    leading_symbols_len = float(len(lead_match.group(0))) if lead_match else 0.0
    log_length = float(len(full_text))
    non_ascii_ratio = sum(1 for c in full_text if ord(c) > 127) / max(len(full_text), 1)
    special_chars_ratio = sum(1 for c in full_text if not c.isalnum() and not c.isspace()) / max(len(full_text), 1)
    priv_keyword_flag = 1.0 if re.search(r"(?i)\b(sudo|su|root|shadow|passwd|chmod|chown|setuid|admin)\b", full_text) else 0.0

    lexical_score, highlights, factors = _compute_lexical_and_xai(full_text, bundle)

    emb = _get_mbert_embedding(template_text, bundle)
    pca_vec = bundle["pca"].transform(emb).astype(np.float32)

    domain_feats = np.array(
        [[
            has_leading_symbols,
            leading_symbols_len,
            log_length,
            non_ascii_ratio,
            special_chars_ratio,
            priv_keyword_flag,
            lexical_score,
        ]],
        dtype=np.float32,
    )
    X_in = np.hstack([domain_feats, pca_vec])
    return X_in, highlights, factors


def _build_windows_features(full_text: str, template_text: str, bundle: Dict[str, Any]) -> Tuple[np.ndarray, List[str], List[FactorItem]]:
    lexical_score, highlights, factors = _compute_lexical_and_xai(full_text, bundle)

    log_length = float(len(full_text))
    special_chars_ratio = sum(1 for c in full_text if not c.isalnum() and not c.isspace()) / max(len(full_text), 1)
    lead_match = re.match(r"^[^A-Za-z0-9\s]+", full_text)
    leading_symbols_flag = 1.0 if lead_match else 0.0
    leading_symbols_len = float(len(lead_match.group(0))) if lead_match else 0.0

    lolbins = re.findall(
        r"(?i)\b(powershell|cmd|certutil|mshta|rundll32|regsvr32|bitsadmin|wmic|cscript|wscript|msiexec|schtasks|net|sc|reg)\b",
        full_text,
    )
    lolbins_count = float(len(lolbins))
    obfuscation_flag = 1.0 if re.search(r"(?i)(-enc\b|-encodedcommand|frombase64|iex\b|invoke-expression|\^|chr\(|\$[a-z0-9_]+\s*=)", full_text) else 0.0
    uppercase_ratio = sum(1 for c in full_text if c.isupper()) / max(len(full_text), 1)

    emb = _get_mbert_embedding(template_text, bundle)
    pca_vec = bundle["pca"].transform(emb).astype(np.float32)

    domain_feats = np.array(
        [[
            lexical_score,
            log_length,
            special_chars_ratio,
            leading_symbols_flag,
            leading_symbols_len,
            lolbins_count,
            obfuscation_flag,
            uppercase_ratio,
        ]],
        dtype=np.float32,
    )
    X_in = np.hstack([domain_feats, pca_vec])
    return X_in, highlights, factors


def _build_network_vector(fields: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, float]]:
    raw_names: List[str] = network_bundle["raw_feature_names"]
    defaults: Dict[str, float] = network_bundle["default_values"]

    raw_vals = np.array(
        [float(fields.get(col, defaults.get(col, 0.0)) or 0.0) for col in raw_names],
        dtype=np.float32,
    ).reshape(1, -1)

    rate = max(float(raw_vals[0, 2]), 0.0)
    srate = max(float(raw_vals[0, 3]), 0.0)
    tot_sum = max(float(raw_vals[0, 5]), 0.0)
    pkt_min = max(float(raw_vals[0, 6]), 0.0)
    pkt_max = max(float(raw_vals[0, 7]), 0.0)
    pkt_avg = max(float(raw_vals[0, 8]), 0.0)
    iat_mean = max(float(raw_vals[0, 10]), 0.0)
    pkt_cnt = max(float(raw_vals[0, 11]), 0.0)
    hdr_len = max(float(raw_vals[0, 12]), 0.0)
    syn_cnt = max(float(raw_vals[0, 13]), 0.0)
    ack_cnt = max(float(raw_vals[0, 14]), 0.0)
    fin_cnt = max(float(raw_vals[0, 15]), 0.0)
    rst_cnt = max(float(raw_vals[0, 16]), 0.0)

    eng = np.array(
        [[
            tot_sum / (pkt_cnt + 1.0),
            srate / (rate + 1.0),
            (syn_cnt + 1.0) / (ack_cnt + 1.0),
            (rst_cnt + fin_cnt) / (pkt_cnt + 1.0),
            (pkt_max - pkt_min) / (pkt_avg + 1.0),
            hdr_len / (tot_sum + 1.0),
            np.log1p(rate),
            np.log1p(iat_mean),
        ]],
        dtype=np.float32,
    )

    X_full = np.nan_to_num(np.hstack([raw_vals, eng]), nan=0.0, posinf=0.0, neginf=0.0)
    metrics_map = dict(zip(network_bundle["feature_names"], X_full[0].tolist()))
    return X_full, metrics_map


# ==============================================================================
# 4. PER-SOURCE INFERENCE HANDLERS
# ==============================================================================
def predict_network(event: IncomingEvent) -> PredictionResponse:
    X_full, m = _build_network_vector(event.fields)
    bin_model = network_bundle["binary_model"]
    thresh = float(network_bundle["best_threshold"])

    prob = float(bin_model.predict_proba(X_full)[0, 1])
    is_attack = prob >= thresh

    if not is_attack:
        attack_type = "normal"
    else:
        multi_model = network_bundle["attack_type_model"]
        le = network_bundle["attack_label_encoder"]
        conf_th = float(network_bundle.get("multiclass_conf_threshold", 0.45))
        unknown_lbl = network_bundle.get("unknown_attack_label", "unknown_network_anomaly")

        m_probs = multi_model.predict_proba(X_full)[0]
        best_cls_idx = int(np.argmax(m_probs))
        if float(m_probs[best_cls_idx]) < conf_th:
            attack_type = unknown_lbl
        else:
            attack_type = str(le.inverse_transform([best_cls_idx])[0])

    highlights = [
        f"rate={m['rate']:.1f} pkts/s",
        f"iat_mean={m['iat_mean']:.4f}",
        f"syn_to_ack={m['syn_to_ack_ratio']:.2f}",
    ]
    factors = [
        FactorItem(feature="Log Inter-Arrival Time (log1p)", impact=round(min(m["log_iat"] / 15.0, 0.99), 4)),
        FactorItem(feature="Outbound Asymmetry (Srate / Rate)", impact=round(float(m["srate_to_rate_ratio"]), 4)),
        FactorItem(feature="Packet Count in Flow", impact=round(min(m["pkt_count"] / 1000.0, 0.99), 4)),
    ]

    return PredictionResponse(
        event_id=event.event_id,
        source_type="network",
        is_attack=is_attack,
        confidence=round(prob if is_attack else (1.0 - prob), 4),
        attack_type=attack_type,
        severity=_compute_severity(is_attack, prob, attack_type),
        highlights=highlights,
        factors=factors,
    )


def predict_host_log(event: IncomingEvent, bundle: Dict[str, Any]) -> PredictionResponse:
    parts = [event.raw_log or ""]
    for k in ("EventID", "Channel", "Image", "CommandLine", "ParentImage", "process", "msg"):
        if k in event.fields and event.fields[k]:
            parts.append(f"{k}={event.fields[k]}")
    full_text = " | ".join(p for p in parts if p).strip() or "empty_log"

    drain = bundle.get("drain_miner")
    if drain is not None:
        res = drain.add_log_message(full_text)
        template_text = res["template_mined"] if isinstance(res, dict) and "template_mined" in res else full_text
    else:
        template_text = full_text

    if event.source_type == "windows":
        X_in, highlights, factors = _build_windows_features(full_text, template_text, bundle)
    else:
        X_in, highlights, factors = _build_linux_features(full_text, template_text, bundle)

    bin_model = bundle["binary_model"]
    thresh = float(bundle["best_threshold"])

    prob = float(bin_model.predict_proba(X_in)[0, 1])
    is_attack = prob >= thresh

    if not is_attack:
        attack_type = "normal"
    else:
        multi_model = bundle.get("attack_type_model")
        le = bundle.get("attack_label_encoder")
        if multi_model is not None and le is not None:
            m_probs = multi_model.predict_proba(X_in)[0]
            best_idx = int(np.argmax(m_probs))
            attack_type = (
                str(le.inverse_transform([best_idx])[0])
                if m_probs[best_idx] >= 0.40
                else f"unknown_{event.source_type}_anomaly"
            )
        else:
            attack_type = f"{event.source_type}_anomaly"

    return PredictionResponse(
        event_id=event.event_id,
        source_type=event.source_type,
        is_attack=is_attack,
        confidence=round(prob if is_attack else (1.0 - prob), 4),
        attack_type=attack_type,
        severity=_compute_severity(is_attack, prob, attack_type),
        highlights=highlights,
        factors=factors,
    )


# ==============================================================================
# 5. UNIFIED ROUTER (WITH TTL CACHE) & FASTAPI ENDPOINTS
# ==============================================================================
def process_event(event: IncomingEvent) -> PredictionResponse:
    cache_payload = f"{event.source_type}:{event.raw_log}:{sorted(event.fields.items())}"
    cache_key = hashlib.sha256(cache_payload.encode("utf-8")).hexdigest()

    if cache_key in prediction_cache:
        cached_resp: PredictionResponse = prediction_cache[cache_key]
        return cached_resp.model_copy(update={"event_id": event.event_id, "cached": True})

    if event.source_type == "network":
        resp = predict_network(event)
    elif event.source_type == "windows":
        resp = predict_host_log(event, windows_bundle)
    else:
        resp = predict_host_log(event, linux_bundle)

    prediction_cache[cache_key] = resp
    return resp


app = FastAPI(title="XAI-ML-IDS Worker", version="1.0.0")


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "device": DEVICE,
        "cache_size": len(prediction_cache),
        "cache_ttl_sec": CACHE_TTL_SECONDS,
        "loaded_models": ["linux", "windows", "network"],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_endpoint(event: IncomingEvent) -> PredictionResponse:
    return process_event(event)
