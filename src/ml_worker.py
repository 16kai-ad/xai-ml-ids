# -*- coding: utf-8 -*-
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

# 1. Configuration and IN-MEMORY TTL-cache
MODELS_DIR = Path(os.getenv("MODELS_DIR", "models"))
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "300"))
CACHE_MAX_SIZE = int(os.getenv("CACHE_MAX_SIZE", "50000"))

prediction_cache: TTLCache = TTLCache(maxsize=CACHE_MAX_SIZE, ttl=CACHE_TTL_SECONDS)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MBERT_MODEL_NAME = "bert-base-multilingual-cased"

print(f"[ML-Worker] Starting up on device={DEVICE} | Cache TTL={CACHE_TTL_SECONDS}s (max={CACHE_MAX_SIZE})")

# 2. Load models & mBERT
linux_bundle = joblib.load(MODELS_DIR / "linux_bundle.pkl")
windows_bundle = joblib.load(MODELS_DIR / "windows_bundle.pkl")
network_bundle = joblib.load(MODELS_DIR / "network_bundle.pkl")

tokenizer = AutoTokenizer.from_pretrained(MBERT_MODEL_NAME)
mbert = AutoModel.from_pretrained(MBERT_MODEL_NAME).to(DEVICE)
mbert.eval()

print("[ML-Worker] All 3 bundles (linux, windows, network) & mBERT loaded successfully!")


# 3. Preprocessing and XAI helpers
def _compute_severity(is_attack: bool, confidence: float, attack_type: str) -> str:
    if not is_attack or attack_type == "normal":
        return "info"
    if confidence >= 0.92 or any(k in attack_type.lower() for k in ("ddos", "lsass", "ransom", "cred", "rce", "injection", "priv")):
        return "critical"
    if confidence >= 0.75:
        return "high"
    if confidence >= 0.50:
        return "medium"
    return "low"


@torch.no_grad()
def _get_mbert_embedding(text: str) -> np.ndarray:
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


def _compute_lexical_score(text: str, bundle: Dict[str, Any]) -> float:
    char_vec = bundle.get("char_vectorizer")
    word_vec = bundle.get("word_vectorizer")
    explainer = bundle.get("token_explainer")
    parts = []
    if char_vec is not None:
        parts.append(char_vec.transform([text]))
    if word_vec is not None:
        parts.append(word_vec.transform([text]))
    if not parts or explainer is None:
        return 0.0

    X_lex = hstack(parts) if len(parts) > 1 else parts[0]
    try:
        if hasattr(explainer, "predict_proba"):
            return float(explainer.predict_proba(X_lex)[0, 1])
        if hasattr(explainer, "decision_function"):
            val = float(explainer.decision_function(X_lex)[0])
            return float(1.0 / (1.0 + np.exp(-np.clip(val, -20, 20))))
    except Exception:
        pass
    return 0.0


def _build_host_features(text: str, template_text: str, bundle: Dict[str, Any], is_windows: bool) -> Tuple[np.ndarray, Dict[str, float]]:
    # 1. mBERT 768 -> PCA 32
    tpl_cache = bundle.get("tpl_to_emb") or {}
    if template_text in tpl_cache:
        emb = np.asarray(tpl_cache[template_text], dtype=np.float32).reshape(1, -1)
    else:
        emb = _get_mbert_embedding(template_text)

    pca = bundle.get("pca")
    if pca is not None:
        pca_feats = pca.transform(emb).astype(np.float32).reshape(-1)
    else:
        pca_feats = emb.reshape(-1)[:32]

    # 2. Handcrafted + lexical features (7 for Linux -> 39 total; 8 for Windows -> 40 total)
    length = float(len(text))
    safe_len = max(length, 1.0)
    lead_match = re.match(r"^[^a-zA-Z0-9\s]+", text)
    leading_len = float(len(lead_match.group(0))) if lead_match else 0.0
    has_leading = 1.0 if leading_len > 0 else 0.0
    non_ascii = float(sum(1 for c in text if ord(c) > 127)) / safe_len
    special_chars = float(sum(1 for c in text if not c.isalnum() and not c.isspace())) / safe_len
    uppercase_ratio = float(sum(1 for c in text if c.isupper())) / safe_len
    lex_score = _compute_lexical_score(text, bundle)

    if is_windows:
        lolbins = len(re.findall(
            r"(?i)\b(powershell|cmd|certutil|mshta|rundll32|regsvr32|bitsadmin|wmic|sc|net|net1|wevtutil|vssadmin|bcdedit|schtasks|at|reg|curl|wget)\b",
            text,
        ))
        obf_flag = 1.0 if re.search(
            r"(?i)(-enc\b|-encodedcommand|-e\s+[A-Za-z0-9+/=]{16,}|frombase64string|\biex\b|invoke-expression|\^|`)",
            text,
        ) else 0.0

        manual = np.array([
            lex_score,
            length,
            special_chars,
            has_leading,
            leading_len,
            float(lolbins),
            obf_flag,
            uppercase_ratio,
        ], dtype=np.float32)
    else:
        priv_flag = 1.0 if re.search(
            r"(?i)\b(sudo|su|root|chmod|chown|setuid|passwd|shadow|wheel|admin|administrator|pkexec|doas)\b",
            text,
        ) else 0.0

        manual = np.array([
            has_leading,
            leading_len,
            length,
            non_ascii,
            special_chars,
            priv_flag,
            lex_score,
        ], dtype=np.float32)

    X_vec = np.concatenate([manual, pca_feats]).reshape(1, -1)
    X_vec = np.nan_to_num(X_vec, nan=0.0, posinf=0.0, neginf=0.0)

    feat_names: List[str] = bundle.get("feature_names") or [f"f_{i}" for i in range(X_vec.shape[1])]
    if X_vec.shape[1] < len(feat_names):
        X_vec = np.hstack([X_vec, np.zeros((1, len(feat_names) - X_vec.shape[1]), dtype=np.float32)])
    elif X_vec.shape[1] > len(feat_names):
        X_vec = X_vec[:, :len(feat_names)]

    feat_map = dict(zip(feat_names, X_vec[0].tolist()))
    return X_vec, feat_map


def _extract_text_xai(text: str, bundle: Dict[str, Any], feat_map: Dict[str, float], max_items: int = 4) -> Tuple[List[str], List[FactorItem]]:
    suspicious_patterns = re.findall(
        r"(?i)(powershell(?:\.exe)?|cmd\.exe|certutil|mshta|rundll32|regsvr32|bitsadmin|mimikatz|lsass|"
        r"SeDebugPrivilege|-enc\b|-encodedcommand|base64|wget|curl|chmod\s+\+x|/etc/shadow|/etc/passwd|"
        r"sudo|nc\s+-e|bash\s+-i|union\s+select|\.\./\.\./|failed\s+password|4625|4672|4688)",
        text,
    )
    highlights = list(dict.fromkeys([m if isinstance(m, str) else m[0] for m in suspicious_patterns]))[:max_items]

    factors: List[FactorItem] = []
    word_vec = bundle.get("word_vectorizer")
    explainer = bundle.get("token_explainer")
    if word_vec is not None and explainer is not None and hasattr(explainer, "coef_"):
        try:
            vec = word_vec.transform([text])
            names = word_vec.get_feature_names_out()
            char_vec = bundle.get("char_vectorizer")
            offset = len(char_vec.get_feature_names_out()) if char_vec is not None else 0
            coefs = explainer.coef_[0]
            nz = vec.nonzero()[1]
            scored = []
            for i in nz:
                if offset + i < len(coefs):
                    w = float(vec[0, i] * coefs[offset + i])
                    if w > 0:
                        scored.append((names[i], w))
            scored.sort(key=lambda x: x[1], reverse=True)
            for tok, w in scored[:3]:
                factors.append(FactorItem(feature=f"Token: '{tok}'", impact=round(min(w, 0.99), 4)))
        except Exception:
            pass

    if not factors:
        lex_val = feat_map.get("Lexical Score (TF-IDF char/word)", feat_map.get("lexical_char_word_score", 0.5))
        factors.append(FactorItem(feature="Lexical TF-IDF Score", impact=round(min(max(float(lex_val), 0.1), 0.99), 4)))
        factors.append(FactorItem(feature="Semantic mBERT PCA Context", impact=0.62))

    return highlights, factors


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


# 4. Inference through every model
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
    for k in ("eventCode", "EventID", "channel", "Channel", "commandLine", "CommandLine", "action", "outcome", "Image", "ParentImage", "process", "msg"):
        if k in event.fields and event.fields[k] is not None and str(event.fields[k]) != "":
            parts.append(f"{k}={event.fields[k]}")
    full_text = " | ".join(p for p in parts if p).strip() or "empty_log"

    drain = bundle.get("drain_miner") or bundle.get("template_miner")
    if drain is not None:
        res = drain.add_log_message(full_text)
        template_text = res["template_mined"] if isinstance(res, dict) and "template_mined" in res else full_text
    else:
        template_text = full_text

    is_windows = event.source_type == "windows"
    X_in, feat_map = _build_host_features(full_text, template_text, bundle, is_windows=is_windows)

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
            attack_type = str(le.inverse_transform([best_idx])[0]) if m_probs[best_idx] >= 0.40 else f"unknown_{event.source_type}_anomaly"
        else:
            attack_type = f"{event.source_type}_anomaly"

    highlights, factors = _extract_text_xai(full_text, bundle, feat_map)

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


# 5. Unified router with TTL-cache & FastAPI endpoints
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
