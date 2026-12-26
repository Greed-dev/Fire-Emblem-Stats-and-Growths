import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fe_charts import (
    DEFAULT_THEME,
    FACTION_THEMES,
    build_duel_curve_fig,
    build_when_to_recruit_fig,
)
from fe_math import (
    STAT_LABELS,
    compare_two_pmfs,
    compute_recruitment_stats,
    compute_stat_distributions,
    convolve_pmfs,
    format_rec_option,
    get_recruitment_options,
    parse_schedule,
    round_half_up,
    to_label,
)

PHYS_STATS = ["hp", "str", "dex", "spd", "def"]
MAG_STATS = ["hp", "mag", "dex", "spd", "res"]
MAG_UNITS = {
    "hubert", "dorothea", "linhardt", "mercedes", "annette",
    "lorenz", "lysithea", "marianne", "manuela", "hanneman",
    "flayn", "constance", "hapi",
}


def relevant_stat_keys(char_id: str, stat_keys: list[str], basis: str) -> list[str]:
    if basis == "All 9 Stats":
        return list(stat_keys)
    if basis == "Physical (HP/Str/Dex/Spd/Def)":
        return [s for s in PHYS_STATS if s in stat_keys]
    if basis == "Magical (HP/Mag/Dex/Spd/Res)":
        return [s for s in MAG_STATS if s in stat_keys]
    target = MAG_STATS if char_id in MAG_UNITS else PHYS_STATS
    return [s for s in target if s in stat_keys]


def _default_unit_schedule(
    char_id: str,
    meta_data: dict,
    class_map: dict[str, dict],
    all_class_labels: list[str],
) -> tuple[pd.DataFrame, dict[int, list[dict]]]:
    mb = meta_data.get("builds", {}).get(char_id)
    if mb and mb.get("schedule"):
        rows = [
            {
                "From Level": s["from"],
                "To Level": s["to"],
                "Class": to_label(class_map, all_class_labels, s["class"], s["tier"]),
            }
            for s in mb["schedule"]
        ]
        dips: dict[int, list[dict]] = {}
        for d in mb.get("extra_certifications", []):
            lbl = to_label(class_map, all_class_labels, d["class"], d["tier"])
            if lbl in class_map:
                dips.setdefault(int(d["level"]), []).append(class_map[lbl])
        return pd.DataFrame(rows), dips

    rows = [
        {"From Level": 1, "To Level": 4, "Class": to_label(class_map, all_class_labels, "Noble", "Unique")},
        {"From Level": 5, "To Level": 9, "Class": to_label(class_map, all_class_labels, "Fighter", "Beginner")},
        {"From Level": 10, "To Level": 19, "Class": to_label(class_map, all_class_labels, "Brigand", "Intermediate")},
        {"From Level": 20, "To Level": 29, "Class": to_label(class_map, all_class_labels, "Wyvern Rider", "Advanced")},
        {"From Level": 30, "To Level": 99, "Class": to_label(class_map, all_class_labels, "Wyvern Lord", "Master")},
    ]
    return pd.DataFrame(rows), {}


def _eval_unit_chapter(
    char: dict,
    opt: dict,
    eval_lv: int,
    sched_df: pd.DataFrame,
    raw_dips: dict[int, list[dict]],
    class_map: dict[str, dict],
    enemy_growth_map: dict,
    player_base_map: dict,
    stat_keys: list[str],
    apply_caps: bool,
    apply_cert_mins: bool,
    apply_aptitude: bool,
) -> dict[str, dict]:
    j_stats = compute_recruitment_stats(
        char, opt, stat_keys, enemy_growth_map, player_base_map, apply_aptitude=apply_aptitude
    )
    _, c_lmap, _ = parse_schedule(sched_df, class_map, eval_lv, start_level=opt["level"])
    c_dips = {lv: cl for lv, cl in raw_dips.items() if opt["level"] <= lv <= eval_lv}
    apt_bonus = 20 if apply_aptitude else 0
    hist = compute_stat_distributions(
        char, j_stats, opt["level"], opt["class"], c_lmap, c_dips,
        stat_keys, eval_lv, apply_caps, apply_cert_mins, aptitude_bonus=apt_bonus,
    )
    return hist[eval_lv]


def _build_proof_df(
    char: dict,
    opt: dict,
    eval_lv: int,
    per_stat: dict[str, dict],
    stat_keys: list[str],
    focus_keys: list[str],
    enemy_growth_map: dict,
    player_base_map: dict,
    apply_aptitude: bool,
) -> pd.DataFrame:
    cls_obj = opt["class"]
    lv = opt["level"]
    eg = enemy_growth_map.get((cls_obj["name"], cls_obj["tier"]), {})
    cb = player_base_map.get((cls_obj["name"], cls_obj["tier"])) or {}
    apt_bonus = 20 if apply_aptitude else 0
    rows = []

    for s in stat_keys:
        base_v = int(char["base_stats"].get(s) or 0)
        pers_g = int(char["growths"].get(s) or 0) + apt_bonus
        en_g = int(eg.get(s) or 0)
        raw_g = pers_g + en_g
        clamped_g = max(5, raw_g)
        flags = []
        if raw_g < 5:
            flags.append("MIN 5%")
        if s in ("def", "res") and clamped_g > 60:
            clamped_g = 60
            flags.append("CAP 60%")

        if opt.get("fixed_stats"):
            join_v = int(opt["fixed_stats"][s])
            calc_str = f"Hardcoded join stat ({join_v})"
        elif lv <= 1:
            join_v = base_v
            calc_str = f"Lv. 1 base ({base_v})"
        else:
            gain_exact = (lv - 1) * clamped_g / 100.0
            gain_int = round_half_up(gain_exact)
            auto_v = base_v + gain_int
            floor_v = int(cb.get(s) or 0)
            join_v = max(auto_v, floor_v)
            calc_str = f"{base_v} + {gain_int} (from {gain_exact:.2f})"
            if floor_v > auto_v:
                flags.append(f"FLOOR {floor_v}")

        proj_mean = per_stat[s]["mean"]
        proj_std = per_stat[s]["std"]
        manual_gain = proj_mean - join_v
        rows.append(
            {
                "Stat": STAT_LABELS[s] + (" ★" if s in focus_keys else ""),
                "Lv.1 Base": base_v,
                "Unit %": f"{pers_g}%" + (" (Apt)" if apt_bonus else ""),
                f"Enemy {cls_obj['name']} %": f"{en_g:+d}%",
                "Eff %": f"{clamped_g}%" + (f" [{', '.join(flags)}]" if flags else ""),
                "Auto-Lv Formula": calc_str,
                f"Join (Lv.{lv})": join_v,
                f"+Manual → Lv.{eval_lv}": f"{manual_gain:+.1f} (±{proj_std:.1f})",
                f"Projected Lv.{eval_lv}": round(proj_mean, 2),
            }
        )
    return pd.DataFrame(rows)


def _explain_rank_diff(
    winner: dict,
    other: dict,
    focus_keys: list[str],
    eval_lv: int,
    label_rank: str,
) -> str:
    diffs = []
    for s in focus_keys:
        d = winner["per_stat"][s]["mean"] - other["per_stat"][s]["mean"]
        diffs.append((STAT_LABELS[s], d))
    diffs.sort(key=lambda x: x[1], reverse=True)
    top_gains = [f"{name} ({d:+.1f})" for name, d in diffs[:3] if d > 0.05]
    losses = [f"{name} ({d:+.1f})" for name, d in reversed(diffs) if d < -0.05][:2]

    w_ch, o_ch = winner["opt"]["chapter"], other["opt"]["chapter"]
    delta = winner["mean"] - other["mean"]
    parts = [f"**{label_rank} — Ch. {o_ch} (Lv. {other['opt']['level']} {other['opt']['class']['name']}):** `{delta:+.2f}` behind #1 (avg **{other['mean']:.2f}** ± {other['std']:.2f}σ)."]

    if top_gains:
        parts.append(f"Ch. {w_ch} leads most in **{', '.join(top_gains)}**.")
    if losses:
        parts.append(f"Ch. {o_ch} actually edges out in **{', '.join(losses)}**.")

    if o_ch <= 2 and w_ch >= 6:
        parts.append(f"Recruiting at Ch. {o_ch} skips **Enemy Intermediate growths**, though it buys early weapon/mastery training.")
    elif o_ch >= 6 and w_ch >= 6:
        rem = max(0, 12 - o_ch)
        parts.append(f"Same Intermediate class tier — Ch. {o_ch} leaves **{rem}** White Clouds chapter(s) before Part 2 for skill ranks/masteries.")
    elif 3 <= o_ch <= 5:
        parts.append("Beginner-tier auto-level window (still plenty of time for Death/Fiendish/Darting Blow & Hit +20).")

    if other["std"] < winner["std"] - 0.1:
        parts.append(f"Lower variance (`±{other['std']:.2f}σ` vs `±{winner['std']:.2f}σ`) — more predictable!")
    elif other["std"] > winner["std"] + 0.1:
        parts.append(f"Wider variance (`±{other['std']:.2f}σ` vs `±{winner['std']:.2f}σ`) — higher lucky ceiling, lower unlucky floor.")

    if eval_lv <= max(winner["opt"]["level"], other["opt"]["level"]):
        parts.append("Evaluated right at the latest join level.")
    return " ".join(parts)


def _build_calendar_timeline_fig(entries: list[dict]) -> go.Figure:
    fig = go.Figure()
    y_labels = [e["name"] for e in entries]

    # Valid recruitment span bars
    for e in entries:
        c_min, c_max = e["min_ch"], e["max_ch"]
        fig.add_trace(
            go.Scatter(
                x=[c_min, c_max],
                y=[e["name"], e["name"]],
                mode="lines",
                line=dict(color="rgba(148,163,184,0.38)", width=8),
                showlegend=False,
                hovertemplate=f"<b>{e['name']}</b><br>Window: Ch. {c_min}–{c_max}<extra></extra>",
            )
        )

    # #3, #2, #1 rank markers (drawn back-to-front so #1 gold star sits on top)
    for rank_key, name, color, symbol, size in [
        ("r3", "#3 Third Best", "#cd7f32", "circle", 10),
        ("r2", "#2 Runner-Up", "#cbd5e1", "diamond", 12),
        ("r1", "#1 Best (Stats)", "#facc15", "star", 16),
    ]:
        xs, ys, hovers = [], [], []
        for e in entries:
            r = e.get(rank_key)
            if not r:
                continue
            xs.append(r["opt"]["chapter"])
            ys.append(e["name"])
            hovers.append(
                f"<b>{e['name']} — {name}</b><br>"
                f"Ch. {r['opt']['chapter']} (Lv. {r['opt']['level']} {r['opt']['class']['name']})<br>"
                f"Avg Total: {r['mean']:.2f} (±{r['std']:.2f}σ)"
            )
        if xs:
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="markers",
                    name=name,
                    marker=dict(color=color, symbol=symbol, size=size, line=dict(color="black", width=0.8)),
                    hovertext=hovers,
                    hovertemplate="%{hovertext}<extra></extra>",
                )
            )

    fig.update_layout(
        title="Recruitment Calendar — Best Chapters per Unit (Click a row in the table below to inspect)",
        xaxis=dict(title="Chapter", tickmode="linear", tick0=1, dtick=1, range=[0.5, 13.5]),
        yaxis=dict(categoryorder="array", categoryarray=list(reversed(y_labels)), title=""),
        height=max(520, len(entries) * 24),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(t=75, b=40, l=20, r=25),
    )
    return fig


def _compute_calendar_data(
    characters: list[dict],
    recruit_data: dict,
    meta_data: dict,
    class_map: dict[str, dict],
    all_class_labels: list[str],
    enemy_growth_map: dict,
    player_base_map: dict,
    stat_keys: list[str],
    compare_lv: int,
    max_chapter_allowed: int,
    stat_basis: str,
    apply_caps: bool,
    apply_cert_mins: bool,
    include_locked: bool,
) -> list[dict]:
    entries = []
    for char in characters:
        if char["is_npc"]:
            continue
        cid = char["id"]
        rec_opts = get_recruitment_options(cid, recruit_data)
        if not include_locked and len(rec_opts) == 1 and rec_opts[0]["chapter"] == 1:
            continue

        sched_df, raw_dips = _default_unit_schedule(cid, meta_data, class_map, all_class_labels)
        focus = relevant_stat_keys(cid, stat_keys, stat_basis)
        use_apt = bool(rec_opts[0].get("aptitude", False))

        valid_opts = [o for o in rec_opts if o["chapter"] <= max_chapter_allowed and o["level"] <= compare_lv]
        if not valid_opts:
            # Keep fixed late joiners (e.g. Gilbert/Jeritza) visible even when compare_lv < join_lv
            valid_opts = [rec_opts[0]]

        ranked = []
        for opt in valid_opts:
            eval_lv = max(compare_lv, opt["level"])
            ps = _eval_unit_chapter(
                char, opt, eval_lv, sched_df, raw_dips, class_map,
                enemy_growth_map, player_base_map, stat_keys,
                apply_caps, apply_cert_mins, use_apt,
            )
            mean_sum = sum(ps[s]["mean"] for s in focus)
            std_sum = math.sqrt(sum(ps[s]["var"] for s in focus))
            ranked.append({"opt": opt, "per_stat": ps, "mean": mean_sum, "std": std_sum, "eval_lv": eval_lv})

        ranked.sort(key=lambda r: (r["mean"], -r["std"]), reverse=True)
        entries.append(
            {
                "cid": cid,
                "name": char["name"],
                "faction": char["faction"],
                "char": char,
                "min_ch": min(o["chapter"] for o in rec_opts),
                "max_ch": max(o["chapter"] for o in rec_opts),
                "rec_opts": rec_opts,
                "focus": focus,
                "use_apt": use_apt,
                "sched_df": sched_df,
                "raw_dips": raw_dips,
                "ranked": ranked,
                "r1": ranked[0] if len(ranked) >= 1 else None,
                "r2": ranked[1] if len(ranked) >= 2 else None,
                "r3": ranked[2] if len(ranked) >= 3 else None,
            }
        )
    entries.sort(key=lambda e: (e["r1"]["opt"]["chapter"] if e["r1"] else 99, e["name"]))
    return entries


def render_recruitment_tab(
    characters: list[dict],
    recruit_data: dict,
    meta_data: dict,
    class_map: dict[str, dict],
    all_class_labels: list[str],
    enemy_growth_map: dict,
    player_base_map: dict,
    stat_keys: list[str],
    stat_display_names: list[str],
    active_char_id: str,
    apply_caps: bool,
    apply_cert_mins: bool,
) -> None:
    st.subheader("Recruitment Calendar & Auto-Level Planner")
    st.caption(
        "Compares every recruitable unit across all valid chapters using exact Monastery auto-leveling "
        "(Enemy class growths, 5% floor, 60% Def/Res cap, half-up rounding, class minimum floors)."
    )

    if not recruit_data.get("characters"):
        st.error("Missing `dataset/three_houses_recruitment.json` — run `python update_recruitment_dataset.py`.")
        return

    c1, c2, c3, c4 = st.columns([1.4, 1.3, 1.4, 0.9])
    with c1:
        compare_lv = st.slider("Evaluate all units at Level", min_value=5, max_value=50, value=23, key="rcal_eval_lv")
    with c2:
        max_ch = st.slider(
            "Latest chapter to recruit",
            min_value=2,
            max_value=13,
            value=12,
            key="rcal_max_ch",
            help="Slide down (e.g. to Ch. 6) to ensure time left for Death/Fiendish/Darting Blow & Hit +20.",
        )
    with c3:
        stat_basis = st.selectbox(
            "Stat ranking basis",
            [
                "All 9 Stats",
                "Build-Relevant (Phys / Mag)",
                "Physical (HP/Str/Dex/Spd/Def)",
                "Magical (HP/Mag/Dex/Spd/Res)",
            ],
            key="rcal_basis",
        )
    with c4:
        st.write("")
        include_locked = st.checkbox("Show Ch. 1 locked", value=False, key="rcal_locked")

    entries = _compute_calendar_data(
        characters, recruit_data, meta_data, class_map, all_class_labels,
        enemy_growth_map, player_base_map, stat_keys,
        compare_lv, max_ch, stat_basis, apply_caps, apply_cert_mins, include_locked,
    )

    st.plotly_chart(_build_calendar_timeline_fig(entries), use_container_width=True)

    # Clickable Calendar Table
    cal_rows = []
    for e in entries:
        def fmt_rank(r):
            if not r:
                return "—"
            return f"Ch.{r['opt']['chapter']} Lv.{r['opt']['level']} ({r['mean']:.1f})"

        cal_rows.append(
            {
                "Unit": e["name"],
                "Faction": e["faction"],
                "Window": f"Ch. {e['min_ch']}–{e['max_ch']}" if e["min_ch"] != e["max_ch"] else f"Ch. {e['min_ch']} (Fixed)",
                "#1 Best": fmt_rank(e["r1"]),
                "#1 Class": e["r1"]["opt"]["class"]["name"] if e["r1"] else "—",
                "#2 Second": fmt_rank(e["r2"]),
                "#3 Third": fmt_rank(e["r3"]),
                "Note": e["rec_opts"][0].get("note", ""),
            }
        )

    st.caption("👇 **Click any row in the calendar table** to inspect the exact math proof, #2 and #3 alternatives, and Head-to-Head odds.")
    cal_event = st.dataframe(
        pd.DataFrame(cal_rows),
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="rcal_table",
    )

    sel_rows = cal_event.selection.rows if cal_event and hasattr(cal_event, "selection") else []
    entry_by_cid = {e["cid"]: e for e in entries}
    if sel_rows:
        selected_cid = entries[sel_rows[0]]["cid"]
    else:
        fallback_cid = active_char_id if active_char_id in entry_by_cid else entries[0]["cid"]
        names_map = {f"{e['name']} ({e['faction']})": e["cid"] for e in entries}
        def_lbl = next(k for k, v in names_map.items() if v == fallback_cid)
        selected_cid = names_map[
            st.selectbox("Or pick a unit to inspect", list(names_map.keys()), index=list(names_map.keys()).index(def_lbl), key="rcal_fallback_sel")
        ]

    ent = entry_by_cid[selected_cid]
    char = ent["char"]
    theme = FACTION_THEMES.get(char["faction"], DEFAULT_THEME)
    r1, r2, r3 = ent["r1"], ent["r2"], ent["r3"]

    st.divider()
    st.subheader(f"Inspector — {char['name']} (Basis: {', '.join(STAT_LABELS[s] for s in ent['focus'])})")
    if ent["rec_opts"][0].get("note"):
        st.caption(ent["rec_opts"][0]["note"])

    # #1 / #2 / #3 Summary Cards
    m_cols = st.columns(3)
    for col, title_tag, r in zip(m_cols, ["#1 Best Chapter", "#2 Second Best", "#3 Third Best"], [r1, r2, r3]):
        if r:
            delta_txt = "Best average" if r is r1 else f"{r['mean'] - r1['mean']:+.2f} vs #1 (±{r['std']:.2f}σ)"
            col.metric(f"{title_tag} — Ch. {r['opt']['chapter']} ({r['opt']['class']['name']})", f"{r['mean']:.2f}", delta_txt)
        else:
            col.metric(title_tag, "—", "No alternative chapter")

    # Why #1 wins, plus #2 and #3 explanations
    if r1 and (r2 or r3):
        with st.expander(f"Why #1 (Ch. {r1['opt']['chapter']}) wins — and why #2 / #3 rank below", expanded=True):
            st.write(
                f"**#1 — Ch. {r1['opt']['chapter']} (joins Lv. {r1['opt']['level']} {r1['opt']['class']['name']}):** "
                f"Projected **{r1['mean']:.2f} ± {r1['std']:.2f}σ** at Lv. {r1['eval_lv']} "
                f"({max(0, r1['eval_lv'] - r1['opt']['level'])} manual level-up(s) after joining)."
            )
            if r2:
                st.write(_explain_rank_diff(r1, r2, ent["focus"], r1["eval_lv"], "#2"))
            if r3:
                st.write(_explain_rank_diff(r1, r3, ent["focus"], r1["eval_lv"], "#3"))
            st.caption("Remember: pure-stat ranking doesn't score extra chapters spent mastering Death/Fiendish/Darting Blow, Hit +20, or Authority/weapon ranks.")

    # Step-by-Step Calculation Proof Table
    proof_opts = [r for r in [r1, r2, r3] if r]
    proof_labels = [f"#{i + 1}: Ch. {r['opt']['chapter']} (Lv. {r['opt']['level']} {r['opt']['class']['name']})" for i, r in enumerate(proof_opts)]
    chosen_proof_lbl = st.radio("Show exact calculation proof for:", proof_labels, horizontal=True, key=f"rcal_proof_{selected_cid}")
    chosen_r = proof_opts[proof_labels.index(chosen_proof_lbl)]
    proof_df = _build_proof_df(
        char, chosen_r["opt"], chosen_r["eval_lv"], chosen_r["per_stat"],
        stat_keys, ent["focus"], enemy_growth_map, player_base_map, ent["use_apt"],
    )
    st.dataframe(proof_df, use_container_width=True, hide_index=True)
    st.caption("★ = included in the selected stat ranking basis. `MIN 5%` / `CAP 60%` = verified FE3H auto-level growth clamps. `FLOOR` = raised to class certification minimum.")

    # Full Chapter Comparison & Head-to-Head Duel for selected unit
    if len(ent["rec_opts"]) >= 2:
        st.markdown(f"#### All Chapters for {char['name']} (at Lv. {compare_lv})")
        wtr_rows = []
        elig = [o for o in ent["rec_opts"] if o["level"] <= compare_lv]
        for o in elig:
            ps = _eval_unit_chapter(
                char, o, compare_lv, ent["sched_df"], ent["raw_dips"], class_map,
                enemy_growth_map, player_base_map, stat_keys,
                apply_caps, apply_cert_mins, ent["use_apt"],
            )
            m = sum(ps[s]["mean"] for s in ent["focus"])
            sd = math.sqrt(sum(ps[s]["var"] for s in ent["focus"]))
            wtr_rows.append(
                {
                    "ch_num": o["chapter"],
                    "Chapter": f"Ch. {o['chapter']}",
                    "Join Lv.": o["level"],
                    "Class": o["class"]["name"],
                    "Mean": m,
                    "Std": sd,
                    "Cap": sum(float(char["max_stats"].get(s) or 0) for s in ent["focus"]) if apply_caps else None,
                    "±1σ": f"{max(0, m - sd):.1f} – {m + sd:.1f}",
                    "±3σ": f"{max(0, m - 3 * sd):.1f} – {m + 3 * sd:.1f}",
                }
            )
        if wtr_rows:
            st.plotly_chart(
                build_when_to_recruit_fig(wtr_rows, r1["opt"]["chapter"], stat_basis, compare_lv, theme),
                use_container_width=True,
            )

        if len(elig) >= 2:
            st.markdown("#### Head-to-Head Duel (Exact Odds)")
            elig_chs = [o["chapter"] for o in elig]
            dc1, dc2, dc3 = st.columns([1.3, 1.3, 1.2])
            def_a = r1["opt"]["chapter"] if r1["opt"]["chapter"] in elig_chs else elig_chs[0]
            def_b = r2["opt"]["chapter"] if (r2 and r2["opt"]["chapter"] in elig_chs) else elig_chs[-1]
            with dc1:
                da_ch = st.selectbox("Chapter A", elig_chs, index=elig_chs.index(def_a), format_func=lambda ch: format_rec_option(next(o for o in elig if o["chapter"] == ch), True), key=f"rcal_da_{selected_cid}")
            with dc2:
                db_ch = st.selectbox("Chapter B", elig_chs, index=elig_chs.index(def_b), format_func=lambda ch: format_rec_option(next(o for o in elig if o["chapter"] == ch), True), key=f"rcal_db_{selected_cid}")
            oa = next(o for o in elig if o["chapter"] == da_ch)
            ob = next(o for o in elig if o["chapter"] == db_ch)
            later_lv = max(oa["level"], ob["level"])
            with dc3:
                at_join = st.checkbox(f"Evaluate at Ch. {max(da_ch, db_ch)} join (Lv. {later_lv})", value=True, key=f"rcal_atjoin_{selected_cid}")

            dlv = later_lv if at_join else compare_lv
            psa = _eval_unit_chapter(char, oa, dlv, ent["sched_df"], ent["raw_dips"], class_map, enemy_growth_map, player_base_map, stat_keys, apply_caps, apply_cert_mins, ent["use_apt"])
            psb = _eval_unit_chapter(char, ob, dlv, ent["sched_df"], ent["raw_dips"], class_map, enemy_growth_map, player_base_map, stat_keys, apply_caps, apply_cert_mins, ent["use_apt"])
            ta = convolve_pmfs([psa[s]["pmf"] for s in ent["focus"]])
            tb = convolve_pmfs([psb[s]["pmf"] for s in ent["focus"]])
            pg, pe, pl = compare_two_pmfs(ta["pmf"], tb["pmf"])
            la, lb = f"Ch. {da_ch}", f"Ch. {db_ch}"

            dm1, dm2, dm3, dm4 = st.columns(4)
            dm1.metric(f"{la} Avg", f"{ta['mean']:.2f}", f"±{ta['std']:.2f}σ")
            dm2.metric(f"{lb} Avg", f"{tb['mean']:.2f}", f"{tb['mean'] - ta['mean']:+.2f} vs {la}")
            dm3.metric(f"Chance {la} > {lb}", f"{pg * 100:.1f}%", f"Tie: {pe * 100:.1f}%")
            dm4.metric(f"Chance {lb} > {la}", f"{pl * 100:.1f}%")

            st.plotly_chart(
                build_duel_curve_fig(ta, tb, la, lb, stat_basis, f"{char['name']} — {la} vs. {lb} at Lv. {dlv}", theme),
                use_container_width=True,
            )