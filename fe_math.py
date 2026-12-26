import bisect
import math

import pandas as pd

STAT_LABELS = {
    "hp": "HP",
    "str": "Str",
    "mag": "Mag",
    "dex": "Dex",
    "spd": "Spd",
    "lck": "Lck",
    "def": "Def",
    "res": "Res",
    "cha": "Cha",
}

RNG_TIER_GUIDE = [
    ("≥ +3.0σ", "Mythic Blessed", "Top ~0.13% (~1 in 740+ runs)"),
    ("+2.0σ to +3.0σ", "Extremely Blessed", "Top ~2.3% (above +2σ)"),
    ("+1.0σ to +2.0σ", "RNG Blessed", "Top ~15.9% (above +1σ)"),
    ("+0.5σ to +1.0σ", "Slightly Blessed", "Modestly above average"),
    ("−0.5σ to +0.5σ", "Right on Average", "Middle ~38% of runs"),
    ("−1.0σ to −0.5σ", "Slightly Unlucky", "Modestly below average"),
    ("−2.0σ to −1.0σ", "Unlucky", "Bottom ~15.9% (below −1σ)"),
    ("−3.0σ to −2.0σ", "Heavily Screwed", "Bottom ~2.3% (below −2σ)"),
    ("≤ −3.0σ", "Cursed", "Bottom ~0.13% (~1 in 740+ runs)"),
]


# ---------------------------------------------------------------------------
# Recruitment Auto-Leveling
# ---------------------------------------------------------------------------
def round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5 + 1e-9))


def get_recruitment_options(char_id: str, recruit_data: dict) -> list[dict]:
    rec = recruit_data.get("characters", {}).get(char_id)
    if not rec:
        return [
            {
                "chapter": 1,
                "level": 1,
                "class": {"name": "Commoner", "tier": "Unique"},
                "fixed_stats": None,
                "aptitude": False,
                "note": "",
            }
        ]

    if rec["mode"] == "fixed":
        return [
            {
                "chapter": rec["chapter"],
                "level": rec["level"],
                "class": rec["class"],
                "fixed_stats": rec.get("fixed_stats"),
                "aptitude": bool(rec.get("aptitude", False)),
                "note": rec.get("note", ""),
            }
        ]

    options = []
    for ch in range(rec["min_chapter"], rec["max_chapter"] + 1):
        lv = 1 + 2 * (ch - 1)
        if rec["mode"] == "chapter_tiers":
            if ch <= 2:
                cls_obj = rec["classes"]["1-2"]
            elif ch <= 5:
                cls_obj = rec["classes"]["3-5"]
            else:
                cls_obj = rec["classes"]["6-12"]
        else:
            cls_obj = rec["class"]

        options.append(
            {
                "chapter": ch,
                "level": lv,
                "class": cls_obj,
                "fixed_stats": None,
                "aptitude": bool(rec.get("aptitude", False)),
                "note": rec.get("note", ""),
            }
        )
    return options


def compute_recruitment_stats(
    char: dict,
    rec_option: dict,
    stat_keys: list[str],
    enemy_growth_map: dict[tuple[str, str], dict],
    player_base_map: dict[tuple[str, str], dict | None],
    apply_aptitude: bool = False,
) -> dict[str, int]:
    """Exact FE3H Monastery auto-level naked personal stats at recruitment."""
    if rec_option.get("fixed_stats"):
        return {s: int(rec_option["fixed_stats"].get(s, 0)) for s in stat_keys}

    lv = rec_option["level"]
    cls_obj = rec_option["class"]
    if lv <= 1:
        return {s: int(char["base_stats"].get(s) or 0) for s in stat_keys}

    eg = enemy_growth_map.get((cls_obj["name"], cls_obj["tier"]), {})
    cb = player_base_map.get((cls_obj["name"], cls_obj["tier"])) or {}
    levels_gained = lv - 1
    apt_bonus = 20 if apply_aptitude else 0

    stats = {}
    for s in stat_keys:
        base_v = int(char["base_stats"].get(s) or 0)
        g = (char["growths"].get(s) or 0) + apt_bonus + (eg.get(s) or 0)
        g = max(5, g)
        if s in ("def", "res"):
            g = min(60, g)
        autolv_v = base_v + round_half_up(levels_gained * g / 100.0)
        floor_v = int(cb.get(s) or 0)
        stats[s] = max(autolv_v, floor_v)
    return stats


def format_rec_option(opt: dict, is_in_house_ch1: bool) -> str:
    tag = "In-House · " if (is_in_house_ch1 and opt["chapter"] == 1) else ""
    return f"Ch. {opt['chapter']} ({tag}Lv. {opt['level']} · {opt['class']['name']})"


# ---------------------------------------------------------------------------
# Class & Schedule Parsing
# ---------------------------------------------------------------------------
def class_label(cls: dict) -> str:
    return f"{cls['name']} [{cls['tier']}]"


def find_class_label(all_labels: list[str], preferred_name: str) -> str:
    for lbl in all_labels:
        if lbl.startswith(f"{preferred_name} ["):
            return lbl
    return all_labels[0]


def to_label(class_map: dict[str, dict], all_labels: list[str], name: str, tier: str) -> str:
    exact = f"{name} [{tier}]"
    return exact if exact in class_map else find_class_label(all_labels, name)


def parse_schedule(
    df: pd.DataFrame,
    class_map: dict[str, dict],
    target_level: int,
    start_level: int = 1,
) -> tuple[list[dict], dict[int, dict], list[int]]:
    segments = []
    for _, row in df.iterrows():
        if pd.isna(row.get("From Level")) or pd.isna(row.get("To Level")) or pd.isna(row.get("Class")):
            continue
        s_lv = max(1, min(99, int(row["From Level"])))
        e_lv = max(1, min(99, int(row["To Level"])))
        if e_lv < s_lv:
            s_lv, e_lv = e_lv, s_lv
        lbl = str(row["Class"])
        if lbl not in class_map:
            continue
        segments.append({"start": s_lv, "end": e_lv, "label": lbl, "class": class_map[lbl]})

    if not segments:
        fallback_lbl = next(iter(class_map.keys()))
        segments = [{"start": 1, "end": target_level, "label": fallback_lbl, "class": class_map[fallback_lbl]}]

    explicit_map: dict[int, dict] = {}
    for seg in segments:
        for lv in range(seg["start"], seg["end"] + 1):
            explicit_map[lv] = seg["class"]

    level_map: dict[int, dict] = {}
    gaps: list[int] = []
    last_cls = segments[0]["class"]
    for lv in range(start_level, target_level + 1):
        if lv in explicit_map:
            last_cls = explicit_map[lv]
        else:
            gaps.append(lv)
        level_map[lv] = last_cls

    return sorted(segments, key=lambda s: (s["start"], s["end"])), level_map, gaps


def extract_raw_dips(df: pd.DataFrame, class_map: dict[str, dict]) -> dict[int, list[dict]]:
    dips: dict[int, list[dict]] = {}
    for _, row in df.iterrows():
        if pd.isna(row.get("Level")) or pd.isna(row.get("Class")):
            continue
        lbl = str(row["Class"])
        if lbl in class_map:
            dips.setdefault(max(1, min(99, int(row["Level"]))), []).append(class_map[lbl])
    return dips


# ---------------------------------------------------------------------------
# Deterministic Progression Simulation
# ---------------------------------------------------------------------------
def simulate_progression(
    char: dict,
    start_stats: dict[str, int | float],
    recruit_level: int,
    recruit_class: dict,
    level_map: dict[int, dict],
    extra_certs: dict[int, list[dict]],
    stat_keys: list[str],
    target_level: int,
    apply_caps: bool,
    apply_cert_mins: bool = True,
    aptitude_bonus: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    current = {s: float(start_stats.get(s) or 0) for s in stat_keys}
    max_stats = {s: float(char["max_stats"].get(s) or 999) for s in stat_keys}
    char_growths = {s: float((char["growths"].get(s) or 0) + aptitude_bonus) for s in stat_keys}

    def snapshot_dict(label: str, lv: int, order: int, cls_name: str, tier: str) -> dict:
        row = {"Level": lv, "Order": order, "Label": label, "Class": cls_name, "Tier": tier}
        for s in stat_keys:
            val = min(current[s], max_stats[s]) if apply_caps else current[s]
            row[STAT_LABELS.get(s, s.upper())] = round(val, 1)
        return row

    def apply_floor(cls_obj: dict, lv: int, reason: str, boosts_log: list[dict], lv_notes: list[str]) -> bool:
        mins = cls_obj.get("base_stats")
        if not apply_cert_mins or not mins:
            return False
        gained = {}
        for s in stat_keys:
            floor_val = float(mins.get(s) or 0)
            if current[s] < floor_val:
                target_val = min(floor_val, max_stats[s]) if apply_caps else floor_val
                if target_val > current[s]:
                    gained[STAT_LABELS.get(s, s.upper())] = round(target_val - current[s], 1)
                    current[s] = target_val
        if gained:
            boosts_log.append({"Level": lv, "Class": cls_obj["name"], "Type": reason, "Boosts": gained})
            summary = ", ".join(f"{k} +{v:.1f}" for k, v in gained.items())
            lv_notes.append(f"{cls_obj['name']}: {summary}")
            return True
        return False

    rows, snapshots, boosts_log = [], [], []
    prev_cls = recruit_class if recruit_level > 1 else None
    snap_order = 0

    for lv in range(recruit_level, target_level + 1):
        active_cls = level_map[lv]
        if lv == recruit_level and recruit_level > 1:
            join_tag = f"LVL {lv} Join"
        elif lv == 1:
            join_tag = "LVL 1 Stats"
        else:
            join_tag = f"LVL {lv} Avg"

        pre_row = snapshot_dict(join_tag, lv, snap_order, active_cls["name"], active_cls["tier"])
        snap_order += 1

        lv_notes: list[str] = []
        boosted = False
        if prev_cls is not None and (active_cls["name"], active_cls["tier"]) != (prev_cls["name"], prev_cls["tier"]):
            boosted = apply_floor(active_cls, lv, "Class Change", boosts_log, lv_notes) or boosted
        for dip_cls in extra_certs.get(lv, []):
            boosted = apply_floor(dip_cls, lv, "Exam Dip", boosts_log, lv_notes) or boosted

        if boosted:
            snapshots.append(pre_row)
            snapshots.append(snapshot_dict(f"LVL {lv} Boost", lv, snap_order, active_cls["name"], active_cls["tier"]))
            snap_order += 1
        else:
            snapshots.append(pre_row)

        table_row = {"Level": lv, "Class": active_cls["name"], "Tier": active_cls["tier"]}
        for s in stat_keys:
            val = min(current[s], max_stats[s]) if apply_caps else current[s]
            table_row[STAT_LABELS.get(s, s.upper())] = round(val, 1)
        table_row["Cert Boost"] = " | ".join(lv_notes)
        rows.append(table_row)

        prev_cls = active_cls
        if lv < target_level:
            mods = active_cls["growth_modifiers"]
            for s in stat_keys:
                total_growth = max(0.0, char_growths[s] + float(mods.get(s) or 0))
                current[s] += total_growth / 100.0
                if apply_caps:
                    current[s] = min(current[s], max_stats[s])

    return pd.DataFrame(rows), pd.DataFrame(snapshots), boosts_log


# ---------------------------------------------------------------------------
# Exact Discrete Probability Distributions & RNG Rating
# ---------------------------------------------------------------------------
def summarize_pmf(dp: dict[int, float]) -> dict:
    mean = sum(val * prob for val, prob in dp.items())
    var = max(0.0, sum(prob * (val - mean) ** 2 for val, prob in dp.items()))
    return {"pmf": dict(dp), "mean": mean, "var": var, "std": math.sqrt(var)}


def convolve_pmfs(pmfs: list[dict[int, float]]) -> dict:
    total: dict[int, float] = {0: 1.0}
    for pmf in pmfs:
        nxt: dict[int, float] = {}
        for s_val, s_prob in total.items():
            if s_prob < 1e-12:
                continue
            for v, p in pmf.items():
                if p < 1e-12:
                    continue
                k = s_val + v
                nxt[k] = nxt.get(k, 0.0) + s_prob * p
        total = nxt
    mass = sum(total.values())
    if mass > 0:
        total = {k: p / mass for k, p in total.items()}
    return summarize_pmf(total)


def compute_stat_distributions(
    char: dict,
    start_stats: dict[str, int | float],
    recruit_level: int,
    recruit_class: dict,
    level_map: dict[int, dict],
    extra_certs: dict[int, list[dict]],
    stat_keys: list[str],
    max_level: int,
    apply_caps: bool,
    apply_cert_mins: bool = True,
    aptitude_bonus: int = 0,
) -> dict[int, dict[str, dict]]:
    def apply_floor_dp(dp: dict[int, float], cls_obj: dict, stat_key: str, cap_val: int | None) -> dict[int, float]:
        mins = cls_obj.get("base_stats")
        if not apply_cert_mins or not mins:
            return dp
        floor_val = int(round(float(mins.get(stat_key) or 0)))
        if cap_val is not None:
            floor_val = min(floor_val, cap_val)
        new_dp: dict[int, float] = {}
        for val, prob in dp.items():
            target = max(val, floor_val)
            new_dp[target] = new_dp.get(target, 0.0) + prob
        return new_dp

    history: dict[int, dict[str, dict]] = {lv: {} for lv in range(recruit_level, max_level + 1)}

    for s in stat_keys:
        base_val = int(round(float(start_stats.get(s) or 0)))
        cap_val = int(round(float(char["max_stats"].get(s) or 999))) if apply_caps else None
        init_val = min(base_val, cap_val) if cap_val is not None else base_val
        dp: dict[int, float] = {init_val: 1.0}
        base_growth = float((char["growths"].get(s) or 0) + aptitude_bonus)
        prev_cls = recruit_class if recruit_level > 1 else None

        for lv in range(recruit_level, max_level + 1):
            active_cls = level_map[lv]
            if prev_cls is not None and (active_cls["name"], active_cls["tier"]) != (prev_cls["name"], prev_cls["tier"]):
                dp = apply_floor_dp(dp, active_cls, s, cap_val)
            for dip_cls in extra_certs.get(lv, []):
                dp = apply_floor_dp(dp, dip_cls, s, cap_val)

            history[lv][s] = summarize_pmf(dp)
            prev_cls = active_cls

            if lv < max_level:
                mod = float(active_cls["growth_modifiers"].get(s) or 0)
                p = max(0.0, (base_growth + mod) / 100.0)
                guaranteed = int(p)
                frac = p - guaranteed

                new_dp: dict[int, float] = {}
                for val, prob in dp.items():
                    v0 = val + guaranteed
                    v1 = v0 + 1
                    if cap_val is not None:
                        v0 = min(v0, cap_val)
                        v1 = min(v1, cap_val)
                    if frac < 1.0:
                        new_dp[v0] = new_dp.get(v0, 0.0) + prob * (1.0 - frac)
                    if frac > 0.0:
                        new_dp[v1] = new_dp.get(v1, 0.0) + prob * frac
                dp = new_dp

    return history


def normal_pdf(x: float, mean: float, std: float) -> float:
    return (1.0 / (std * math.sqrt(2.0 * math.pi))) * math.exp(-0.5 * ((x - mean) / std) ** 2)


def rng_verdict(z: float, std: float, p_le: float, p_ge: float) -> tuple[str, str]:
    if std < 1e-6:
        if p_le == 0.0:
            return "Above Max Possible", "#15803d"
        if p_ge == 0.0:
            return "Below Min Possible", "#b91c1c"
        return "Guaranteed", "#60a5fa"
    if p_ge == 0.0:
        return "Beyond Cap / Boosted", "#15803d"
    if p_le == 0.0:
        return "Below Possible Min", "#b91c1c"
    if z >= 3.0:
        return "Mythic Blessed", "#059669"
    if z >= 2.0:
        return "Extremely Blessed", "#16a34a"
    if z >= 1.0:
        return "RNG Blessed", "#22c55e"
    if z >= 0.5:
        return "Slightly Blessed", "#86efac"
    if z > -0.5:
        return "Right on Average", "#60a5fa"
    if z > -1.0:
        return "Slightly Unlucky", "#fbbf24"
    if z > -2.0:
        return "Unlucky", "#f59e0b"
    if z > -3.0:
        return "Heavily Screwed", "#ef4444"
    return "Cursed", "#b91c1c"


def format_rarity(actual: int, mean: float, p_le: float, p_ge: float, std: float) -> str:
    if std < 1e-6:
        return "Guaranteed" if p_le > 0 and p_ge > 0 else "Impossible*"
    if p_ge == 0.0 or p_le == 0.0:
        return "Impossible*"

    def one_in(prob: float) -> str:
        odds = 1.0 / prob
        if odds >= 10000:
            return f"~1 in {odds:,.0f}"
        if odds >= 100:
            return f"~1 in {odds:.0f}"
        return f"~1 in {odds:.1f}"

    if abs(actual - mean) < 1e-6:
        return "Exact Avg"
    if actual > mean:
        return f"Top {p_ge * 100:.1f}% ({one_in(p_ge)})"
    return f"Bottom {p_le * 100:.1f}% ({one_in(p_le)})"


def evaluate_rng_entry(label: str, actual: int, dist: dict) -> dict:
    pmf, mean, std = dist["pmf"], dist["mean"], dist["std"]
    diff = actual - mean
    z = (diff / std) if std > 1e-6 else 0.0
    p_le = sum(p for k, p in pmf.items() if k <= actual)
    p_ge = sum(p for k, p in pmf.items() if k >= actual)
    p_eq = pmf.get(actual, 0.0)
    verdict, color = rng_verdict(z, std, p_le, p_ge)
    return {
        "label": label,
        "actual": actual,
        "mean": mean,
        "std": std,
        "diff": diff,
        "z": z,
        "p_le": p_le,
        "p_ge": p_ge,
        "p_eq": p_eq,
        "verdict": verdict,
        "color": color,
        "rarity": format_rarity(actual, mean, p_le, p_ge, std),
    }


def compare_two_pmfs(pmf_a: dict[int, float], pmf_b: dict[int, float]) -> tuple[float, float, float]:
    """Return exact (P(A > B), P(A == B), P(A < B)) for independent discrete PMFs."""
    b_keys = sorted(pmf_b.keys())
    b_cum_lt: dict[int, float] = {}
    running = 0.0
    for k in b_keys:
        b_cum_lt[k] = running
        running += pmf_b[k]

    p_gt, p_eq = 0.0, 0.0
    for a, pa in pmf_a.items():
        if pa < 1e-12:
            continue
        if a in pmf_b:
            p_eq += pa * pmf_b[a]
            p_gt += pa * b_cum_lt[a]
        else:
            idx = bisect.bisect_left(b_keys, a)
            if idx == len(b_keys):
                p_gt += pa * running
            elif idx > 0:
                p_gt += pa * b_cum_lt[b_keys[idx]]

    return p_gt, p_eq, max(0.0, 1.0 - p_gt - p_eq)


# ---------------------------------------------------------------------------
# Explorer DataFrame Builders
# ---------------------------------------------------------------------------
def build_characters_df(characters: list[dict], stat_keys: list[str], metric: str) -> pd.DataFrame:
    rows = []
    for c in characters:
        stats = c[metric]
        row = {"Name": c["name"], "Faction": c["faction"], "NPC": c["is_npc"]}
        total = 0
        for s in stat_keys:
            val = stats.get(s) or 0
            row[STAT_LABELS.get(s, s.upper())] = val
            total += val
        row["Total"] = total
        rows.append(row)
    return pd.DataFrame(rows)


def build_classes_df(classes: list[dict], stat_keys: list[str], field: str = "growth_modifiers") -> pd.DataFrame:
    rows = []
    for cls in classes:
        stats = cls.get(field)
        if stats is None:
            continue
        row = {"Class": cls["name"], "Tier": cls["tier"]}
        total = 0
        for s in stat_keys:
            val = stats.get(s) or 0
            row[STAT_LABELS.get(s, s.upper())] = val
            total += val
        row["Total"] = total
        rows.append(row)
    return pd.DataFrame(rows)