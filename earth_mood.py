#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
import json
import math
import argparse
import sys
import csv
from dataclasses import dataclass
from typing import Dict, Any, Tuple

@dataclass
class FeatureConfig:
    scale: float
    clip: float = 3.0

FEATURES: Dict[str, FeatureConfig] = {
    "global_mean_temp_anomaly": FeatureConfig(scale=1.0, clip=4.0),
    "precip_anomaly":           FeatureConfig(scale=10.0, clip=3.0),
    "storm_count":              FeatureConfig(scale=50.0, clip=3.0),
    "extreme_temp_events":      FeatureConfig(scale=50.0, clip=3.0),
    "drought_area_pct":         FeatureConfig(scale=20.0, clip=3.0),
    "sunshine_anomaly":         FeatureConfig(scale=2.0, clip=3.0),
    "wind_anomaly":             FeatureConfig(scale=2.0, clip=3.0),
    "snowfall_anomaly":         FeatureConfig(scale=10.0, clip=3.0),
    "lightning_count":          FeatureConfig(scale=100.0, clip=3.0),
}

WEIGHTS: Dict[str, Dict[str, float]] = {
    "喜": {
        "global_mean_temp_anomaly": -1.0,
        "precip_anomaly":           -0.4,
        "storm_count":              -1.0,
        "extreme_temp_events":      -0.8,
        "drought_area_pct":         -0.6,
        "sunshine_anomaly":         +0.8,
        "wind_anomaly":             -0.5,
        "snowfall_anomaly":         +0.1,
        "lightning_count":          -0.6,
    },
    "怒": {
        "global_mean_temp_anomaly": +0.8,
        "precip_anomaly":           +0.5,
        "storm_count":              +1.2,
        "extreme_temp_events":      +1.0,
        "drought_area_pct":         +0.4,
        "sunshine_anomaly":         -0.2,
        "wind_anomaly":             +0.9,
        "snowfall_anomaly":         +0.2,
        "lightning_count":          +1.0,
    },
    "哀": {
        "global_mean_temp_anomaly": -0.6,
        "precip_anomaly":           +0.6,
        "storm_count":              +0.2,
        "extreme_temp_events":      +0.4,
        "drought_area_pct":         +0.9,
        "sunshine_anomaly":         -1.0,
        "wind_anomaly":             +0.2,
        "snowfall_anomaly":         -0.1,
        "lightning_count":          +0.1,
    },
    "楽": {
        "global_mean_temp_anomaly": +0.2,
        "precip_anomaly":           +0.2,
        "storm_count":              -0.6,
        "extreme_temp_events":      -0.6,
        "drought_area_pct":         -0.5,
        "sunshine_anomaly":         +0.9,
        "wind_anomaly":             +0.1,
        "snowfall_anomaly":         +0.3,
        "lightning_count":          -0.2,
    },
}

EMOJI = {"喜": "😊", "怒": "😠", "哀": "😢", "楽": "🥳"}

def zscore(value: float, cfg: FeatureConfig) -> float:
    if value is None:
        return 0.0
    z = value / (cfg.scale if cfg.scale != 0 else 1.0)
    limit = cfg.clip
    z = max(-limit, min(limit, z))
    return z

def normalize_features(raw: Dict[str, float]) -> Dict[str, float]:
    norm = {}
    for k, cfg in FEATURES.items():
        v = raw.get(k, 0.0)
        norm[k] = zscore(float(v), cfg)
    return norm

def emotion_scores(norm: Dict[str, float]) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for emo, w in WEIGHTS.items():
        s = 0.0
        for k, wk in w.items():
            s += wk * norm.get(k, 0.0)
        scores[emo] = s
    return scores

def softmax(scores: Dict[str, float]) -> Dict[str, float]:
    m = max(scores.values()) if scores else 0.0
    exps = {k: math.exp(v - m) for k, v in scores.items()}
    total = sum(exps.values()) or 1.0
    return {k: v / total for k, v in exps.items()}

def bar(p: float, width: int = 20) -> str:
    n = int(round(p * width))
    return "█" * n + "·" * (width - n)

def render_console(scores: Dict[str, float]) -> str:
    probs = softmax(scores)
    dominant = max(probs.items(), key=lambda kv: kv[1])
    lines = []
    lines.append("=== EarthMood 今日の地球の感情 ===")
    lines.append("")
    for emo in ["喜", "楽", "哀", "怒"]:
        p = probs.get(emo, 0.0)
        lines.append(f"{EMOJI[emo]} {emo}: {p:5.1%}  |{bar(p)}|")
    lines.append("")
    lines.append(f"支配的感情: {EMOJI[dominant[0]]} {dominant[0]}  (確率 {dominant[1]:.1%})")
    return "\n".join(lines)

def run(data: Dict[str, Any], as_json: bool = False):
    norm = normalize_features(data)
    scores = emotion_scores(norm)
    if as_json:
        probs = softmax(scores)
        dominant = max(probs.items(), key=lambda kv: kv[1])
        out = {
            "scores": scores,
            "probs": probs,
            "dominant": {"emotion": dominant[0], "prob": dominant[1], "emoji": EMOJI[dominant[0]]},
            "normalized_features": norm,
        }
        return json.dumps(out, ensure_ascii=False, indent=2), scores
    else:
        return render_console(scores), scores

def main():
    parser = argparse.ArgumentParser(description="EarthMood: 地球の感情を推定して表示")
    parser.add_argument("--input", "-i", type=str, help="入力JSON/CSVパス。省略時は標準入力から(JSON)")
    parser.add_argument("--json", action="store_true", help="JSONで出力")
    args = parser.parse_args()

    if args.input:
        if args.input.lower().endswith(".csv"):
            with open(args.input, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                row = next(reader)
                data = {k: float(v) for k, v in row.items() if k}
        else:
            with open(args.input, "r", encoding="utf-8") as f:
                data = json.load(f)
    else:
        data = json.load(sys.stdin)

    text, _ = run(data, as_json=args.json)
    print(text)

if __name__ == "__main__":
    sample = {
        "global_mean_temp_anomaly": +0.4,
        "precip_anomaly": -2.0,
        "storm_count": 20,
        "extreme_temp_events": 10,
        "drought_area_pct": 12.0,
        "sunshine_anomaly": +0.8,
        "wind_anomaly": +0.1,
        "snowfall_anomaly": +1.0,
        "lightning_count": 30,
    }
    text, _ = run(sample, as_json=False)
    print(text)
