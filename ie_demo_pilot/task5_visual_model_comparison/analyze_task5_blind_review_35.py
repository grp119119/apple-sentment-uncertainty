"""Unblind and cross-analyze the 35-sample single-reviewer muted-video blind review
against EmotionTalk dataset labels and Task 5 Groups A / B / C.

Saves full structured JSON to `outputs/task5_new_35_blind_review_analysis.json`.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ie_demo_pilot.task5_visual_model_comparison.build_task5_manifest import EKMAN_7_ORDER, TASK5_OUT_DIR
from ie_demo_pilot.task5_visual_model_comparison.run_task5_comparison import NEW_OUT_JSONL

BLIND_DIR = Path(__file__).resolve().parent / "blind_review_35"
KEY_JSON = BLIND_DIR / "DO_NOT_OPEN_BEFORE_REVIEW_blind_key_35.json"
CSV_PATH = BLIND_DIR / "results" / "real" / "reviewer_1" / "reviewer_1_blind_review_35.csv"
SESSION_JSON = BLIND_DIR / "results" / "real" / "reviewer_1" / "session.json"
OUT_JSON = TASK5_OUT_DIR / "task5_new_35_blind_review_analysis.json"


def _multiclass_brier(dists: list[dict[str, float]], labels: list[str]) -> float | None:
    if not dists:
        return None
    scores = []
    for dist, gt in zip(dists, labels):
        sq = sum((float(dist.get(cls, 0.0)) - (1.0 if cls == gt else 0.0)) ** 2 for cls in EKMAN_7_ORDER)
        scores.append(sq)
    return round(float(np.mean(scores)), 4)


def _macro_f1(y_true: list[str], y_pred: list[str]) -> float | None:
    if not y_true:
        return None
    present = sorted(set(y_true))
    return round(float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)), 4)


def _eval_subset(items: list[dict[str, Any]], label_field: str) -> dict[str, Any]:
    sub = [it for it in items if it[label_field] in EKMAN_7_ORDER]
    n = len(sub)
    out: dict[str, Any] = {"n": n}
    for g in ("A", "B", "C"):
        vis_preds = [it["groups"][g]["visual_dominant"]["emotion"] for it in sub]
        fus_preds = [it["groups"][g]["fused_dominant"]["emotion"] for it in sub]
        gts = [it[label_field] for it in sub]
        vis_dists = [it["groups"][g]["visual_distribution"] for it in sub]
        fus_dists = [it["groups"][g]["fused_distribution"] for it in sub]

        vis_hit = sum(1 for p, y in zip(vis_preds, gts) if p == y)
        fus_hit = sum(1 for p, y in zip(fus_preds, gts) if p == y)
        modes = Counter(it["groups"][g]["ours"]["mode"] for it in sub)
        out[g] = {
            "visual_hit": f"{vis_hit}/{n}",
            "visual_rate": round(vis_hit / n, 4) if n else None,
            "visual_macro_f1": _macro_f1(gts, vis_preds),
            "visual_brier": _multiclass_brier(vis_dists, gts),
            "fused_hit": f"{fus_hit}/{n}",
            "fused_rate": round(fus_hit / n, 4) if n else None,
            "fused_macro_f1": _macro_f1(gts, fus_preds),
            "fused_brier": _multiclass_brier(fus_dists, gts),
            "ours_modes": {m: modes.get(m, 0) for m in ("DIRECT", "TENTATIVE", "CONFIRM")},
        }
    return out


def main() -> int:
    key_doc = json.loads(KEY_JSON.read_text(encoding="utf-8"))
    key_by_bid = {m["blind_id"]: m for m in key_doc["mapping"]}
    sess = json.loads(SESSION_JSON.read_text(encoding="utf-8"))

    model_rows = [json.loads(l) for l in NEW_OUT_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    model_by_sid = {r["sample_id"]: r for r in model_rows}

    with open(CSV_PATH, encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 35, f"Expected 35 blind review rows, got {len(csv_rows)}"

    merged: list[dict[str, Any]] = []
    for crow in csv_rows:
        bid = crow["blind_id"]
        k = key_by_bid[bid]
        sid = k["sample_id"]
        m = model_by_sid[sid]

        human_emo = crow["emotion"]
        clarity = int(crow["clarity_confidence"])
        tags = [t for t in crow["visual_tags"].split("|") if t]
        aud_emo = m["shared_multimodal"]["audio_dominant"]["emotion"]
        txt_emo = m["shared_multimodal"]["text_dominant"]["emotion"]

        # Define visual clarity vs visual ambiguity from independent human blind review:
        # Visually clear: decisive emotion + clarity >= 4 + not tagged "mixed/changing"
        visually_clear = (
            human_emo != "cannot_judge"
            and clarity >= 4
            and "情绪混合或有变化" not in tags
        )
        # Multimodal alignment with human visual judgment
        audio_matches_human_vis = (human_emo == aud_emo)
        dataset_matches_human_vis = (human_emo == m["dataset_ekman"])

        merged.append(
            {
                "blind_id": bid,
                "order_in_manifest": k["order_in_manifest"],
                "tag": m["tag"],
                "sample_id": sid,
                "dataset_ekman": m["dataset_ekman"],
                "agreement_tier": m["agreement_tier"],
                "annotator_vote_count": m["annotator_vote_count"],
                "human_visual_emotion": human_emo,
                "human_clarity_confidence": clarity,
                "human_visual_tags": tags,
                "human_notes": crow["notes"],
                "visually_clear_by_human": visually_clear,
                "dataset_matches_human_vis": dataset_matches_human_vis,
                "audio_dominant": aud_emo,
                "text_dominant": txt_emo,
                "audio_matches_human_vis": audio_matches_human_vis,
                "asr_transcript": m["shared_multimodal"]["asr_transcript"],
                "playback_coverage": float(crow["watched_coverage_ratio"]),
                "play_count": int(crow["play_count"]),
                "seek_blocked_count": int(crow["seek_blocked_count"]),
                "groups": m["groups"],
            }
        )

    merged.sort(key=lambda x: x["order_in_manifest"])

    # Partition subsets based on independent human visual blind review
    vis_clear_all = [x for x in merged if x["visually_clear_by_human"]]
    vis_ambig_all = [x for x in merged if not x["visually_clear_by_human"]]
    # Clear multimodal alignment: visually clear AND audio matches human visual judgment
    clear_av_aligned = [x for x in merged if x["visually_clear_by_human"] and x["audio_matches_human_vis"]]
    # Credible ambiguity: visually ambiguous (clarity <= 3 or mixed/cannot_judge) OR genuine audio != human visual
    credible_ambig = [x for x in merged if (not x["visually_clear_by_human"]) or (not x["audio_matches_human_vis"])]

    # Audit every Group C DIRECT & TENTATIVE shift against human visual judgment
    c_direct_audit = []
    c_mode_shifts_from_b = []
    c_anger_overpred_audit = []

    for x in merged:
        ga, gb, gc = x["groups"]["A"], x["groups"]["B"], x["groups"]["C"]
        row_brief = {
            "tag": x["tag"],
            "blind_id": x["blind_id"],
            "sample_id": x["sample_id"],
            "dataset_ekman": x["dataset_ekman"],
            "votes": f"{x['annotator_vote_count']}/5",
            "human_vis": x["human_visual_emotion"],
            "clarity": x["human_clarity_confidence"],
            "tags": x["human_visual_tags"],
            "notes": x["human_notes"],
            "aud": x["audio_dominant"],
            "txt": x["text_dominant"],
            "A_vis": ga["visual_dominant"]["emotion"],
            "B_vis": gb["visual_dominant"]["emotion"],
            "C_vis": gc["visual_dominant"]["emotion"],
            "C_vis_prob": gc["visual_dominant"]["probability"],
            "C_fus": gc["fused_dominant"]["emotion"],
            "C_HMC": [gc["uncertainty"]["predictive_entropy"], gc["uncertainty"]["top_two_margin"], gc["uncertainty"]["cross_modal_disagreement"]],
            "A_ours": ga["ours"]["mode"],
            "B_ours": gb["ours"]["mode"],
            "C_ours": gc["ours"]["mode"],
            "C_action": gc["ours"]["support_action"],
            "asr": x["asr_transcript"],
        }
        if gc["ours"]["mode"] == "DIRECT":
            c_direct_audit.append(row_brief)
        if gc["ours"]["mode"] != gb["ours"]["mode"]:
            c_mode_shifts_from_b.append(row_brief)
        if gc["visual_dominant"]["emotion"] == "anger" and x["human_visual_emotion"] != "anger":
            c_anger_overpred_audit.append(row_brief)

    # Human vs EmotionTalk dataset agreement diagnostic
    ds_eq_human_all = sum(1 for x in merged if x["dataset_matches_human_vis"])
    ds_eq_human_5of5 = sum(1 for x in merged if x["agreement_tier"] == "high_agreement_5of5" and x["dataset_matches_human_vis"])
    ds_eq_human_maj = sum(1 for x in merged if x["agreement_tier"] != "high_agreement_5of5" and x["dataset_matches_human_vis"])

    out = {
        "analysis_name": "Task 5 New 35-Sample Single-Reviewer Muted-Video Blind Review Unblinding",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reviewer_scope_note": "Single independent human reviewer (exploratory visual ground-truth check on muted videos only; n=35, 100% playback coverage, 0 seek blocked).",
        "playback_audit": {
            "n": len(merged),
            "locked": bool(sess.get("locked")),
            "min_coverage": min(x["playback_coverage"] for x in merged),
            "total_seek_blocked": sum(x["seek_blocked_count"] for x in merged),
            "human_emotion_distribution": dict(sorted(Counter(x["human_visual_emotion"] for x in merged).items())),
            "human_clarity_distribution": dict(sorted(Counter(x["human_clarity_confidence"] for x in merged).items())),
        },
        "human_vs_emotiontalk_dataset": {
            "all_35": f"{ds_eq_human_all}/35 ({round(ds_eq_human_all/35*100, 1)}%)",
            "high_agreement_5of5_n21": f"{ds_eq_human_5of5}/21 ({round(ds_eq_human_5of5/21*100, 1)}%)",
            "non_unanimous_3or4of5_n14": f"{ds_eq_human_maj}/14 ({round(ds_eq_human_maj/14*100, 1)}%)",
        },
        "model_alignment_vs_human_visual": {
            "all_35": _eval_subset(merged, "human_visual_emotion"),
            "visually_clear_n": _eval_subset(vis_clear_all, "human_visual_emotion"),
            "visually_ambiguous_n": _eval_subset(vis_ambig_all, "human_visual_emotion"),
            "clear_visual_AND_audio_aligned": _eval_subset(clear_av_aligned, "human_visual_emotion"),
            "credible_ambiguity_visual_OR_av_mismatch": _eval_subset(credible_ambig, "human_visual_emotion"),
        },
        "group_C_anger_false_positives_vs_human": {
            "total_C_predicted_anger": sum(1 for x in merged if x["groups"]["C"]["visual_dominant"]["emotion"] == "anger"),
            "human_agreed_anger": sum(1 for x in merged if x["groups"]["C"]["visual_dominant"]["emotion"] == "anger" and x["human_visual_emotion"] == "anger"),
            "false_positive_anger_count": len(c_anger_overpred_audit),
            "false_positive_anger_causing_non_confirm_ours": sum(1 for x in c_anger_overpred_audit if x["C_ours"] != "CONFIRM"),
            "cases": c_anger_overpred_audit,
        },
        "group_C_direct_audit": c_direct_audit,
        "group_B_to_C_ours_mode_shifts": c_mode_shifts_from_b,
        "per_sample_full_table": [
            {
                "order": x["order_in_manifest"],
                "blind_id": x["blind_id"],
                "tag": x["tag"],
                "sample_id": x["sample_id"],
                "dataset_ekman": x["dataset_ekman"],
                "votes": f"{x['annotator_vote_count']}/5",
                "human_vis": x["human_visual_emotion"],
                "clarity": x["human_clarity_confidence"],
                "tags": x["human_visual_tags"],
                "notes": x["human_notes"],
                "visually_clear": x["visually_clear_by_human"],
                "aud": x["audio_dominant"],
                "txt": x["text_dominant"],
                "A": {"vis": x["groups"]["A"]["visual_dominant"]["emotion"], "p": x["groups"]["A"]["visual_dominant"]["probability"], "fus": x["groups"]["A"]["fused_dominant"]["emotion"], "ours": x["groups"]["A"]["ours"]["mode"]},
                "B": {"vis": x["groups"]["B"]["visual_dominant"]["emotion"], "p": x["groups"]["B"]["visual_dominant"]["probability"], "fus": x["groups"]["B"]["fused_dominant"]["emotion"], "ours": x["groups"]["B"]["ours"]["mode"]},
                "C": {"vis": x["groups"]["C"]["visual_dominant"]["emotion"], "p": x["groups"]["C"]["visual_dominant"]["probability"], "fus": x["groups"]["C"]["fused_dominant"]["emotion"], "ours": x["groups"]["C"]["ours"]["mode"], "H": x["groups"]["C"]["uncertainty"]["predictive_entropy"], "M": x["groups"]["C"]["uncertainty"]["top_two_margin"], "C_conf": x["groups"]["C"]["uncertainty"]["cross_modal_disagreement"]},
            }
            for x in merged
        ],
    }

    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved unblinded analysis to {OUT_JSON}\n")

    print("=== HUMAN vs EMOTIONTALK DATASET ===")
    print(json.dumps(out["human_vs_emotiontalk_dataset"], indent=2, ensure_ascii=False))
    print("Human emotion dist:", out["playback_audit"]["human_emotion_distribution"])
    print("Human clarity dist:", out["playback_audit"]["human_clarity_distribution"])

    print("\n=== MODEL ALIGNMENT VS HUMAN VISUAL BLIND REVIEW (n=35) ===")
    for k, v in out["model_alignment_vs_human_visual"].items():
        print(f"-- {k} (n={v['n']}) --")
        for g in ("A", "B", "C"):
            gg = v[g]
            print(f"  {g}: vis={gg['visual_hit']} ({gg['visual_rate']}) F1={gg['visual_macro_f1']} Brier={gg['visual_brier']} | fus={gg['fused_hit']} ({gg['fused_rate']}) | Ours={gg['ours_modes']}")

    print("\n=== GROUP C ANGER FALSE POSITIVES VS HUMAN ===")
    ca = out["group_C_anger_false_positives_vs_human"]
    print(f"Total C predicted anger={ca['total_C_predicted_anger']} | Human agreed anger={ca['human_agreed_anger']} | False-positive anger={ca['false_positive_anger_count']} | FP anger causing non-CONFIRM Ours={ca['false_positive_anger_causing_non_confirm_ours']}")
    for c in ca["cases"]:
        print(f"  {c['tag']:22s} ({c['blind_id']}) ds={c['dataset_ekman']:8s} human={c['human_vis']:8s}(c={c['clarity']}) aud={c['aud']:8s} | C_vis=anger({c['C_vis_prob']:.2f}) | B:{c['B_ours']:9s} -> C:{c['C_ours']:9s} | notes={c['notes']!r}")

    print("\n=== GROUP C DIRECT AUDIT (3 cases) ===")
    for c in out["group_C_direct_audit"]:
        print(f"  {c['tag']:22s} ({c['blind_id']}) ds={c['dataset_ekman']:8s} human={c['human_vis']:8s}(c={c['clarity']}) aud={c['aud']:8s} txt={c['txt']:8s} | C_vis={c['C_vis']}({c['C_vis_prob']:.2f}) C_fus={c['C_fus']} HMC={c['C_HMC']} | C_ours={c['C_ours']}/{c['C_action']} | notes={c['notes']!r}")

    print("\n=== ALL 15 B->C OURS MODE SHIFTS VS HUMAN ===")
    for c in out["group_B_to_C_ours_mode_shifts"]:
        print(f"  {c['tag']:22s} ({c['blind_id']}) ds={c['dataset_ekman']:8s} human={c['human_vis']:8s}(c={c['clarity']}) aud={c['aud']:8s} | B_vis={c['B_vis']:8s} C_vis={c['C_vis']:8s}({c['C_vis_prob']:.2f}) | B:{c['B_ours']:9s} -> C:{c['C_ours']:9s} | tags={c['tags']} notes={c['notes']!r}")

    print("\n=== FULL 35-ROW TABLE (HUMAN vs A/B/C) ===")
    for r in out["per_sample_full_table"]:
        print(f"  {r['order']:02d} {r['blind_id']} {r['tag']:22s} ds={r['dataset_ekman']:8s} hum={r['human_vis']:8s}(c={r['clarity']},clr={int(r['visually_clear'])}) aud={r['aud']:8s} | A={r['A']['vis']:8s}({r['A']['ours'][:4]}) B={r['B']['vis']:8s}({r['B']['ours'][:4]}) C={r['C']['vis']:8s}({r['C']['p']:.2f},{r['C']['ours'][:4]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
