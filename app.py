import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from fe_charts import (
    DEFAULT_THEME,
    FACTION_THEMES,
    build_bell_curve_fig,
    build_bell_grid_fig,
    build_layered_area_chart,
    build_variance_band_fig,
    build_variance_grid_fig,
    build_zscore_bar_fig,
    render_heatmap,
)
from fe_math import (
    RNG_TIER_GUIDE,
    STAT_LABELS,
    build_characters_df,
    build_classes_df,
    class_label,
    compute_recruitment_stats,
    compute_stat_distributions,
    convolve_pmfs,
    evaluate_rng_entry,
    extract_raw_dips,
    find_class_label,
    format_rec_option,
    get_recruitment_options,
    parse_schedule,
    simulate_progression,
    to_label,
)
from fe_recruitment import render_recruitment_tab
from fe_storage import (
    IS_RENDER,
    file_signature,
    init_slot_state,
    load_game_data,
    mark_backup_downloaded,
    now_clock,
    now_iso,
    parse_imported_slots,
    persist_slots_to_disk,
    record_change,
    render_save_status_badge,
    save_unit_to_slot,
    serialize_dips,
    serialize_schedule,
    slugify_id,
    unique_slot_id,
)

st.set_page_config(
    page_title="Fire Emblem: Three Houses — Stats & Growths",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Load Data & Initialize Save Slots
# ---------------------------------------------------------------------------
stat_keys, characters, player_classes, enemy_classes, meta_data, recruit_data = load_game_data("three_houses")
char_by_id = {c["id"]: c for c in characters}
stat_display_names = [STAT_LABELS.get(s, s.upper()) for s in stat_keys]
class_map = {class_label(c): c for c in player_classes}
enemy_growth_map = {(c["name"], c["tier"]): c["growth_modifiers"] for c in enemy_classes}
player_base_map = {(c["name"], c["tier"]): c.get("base_stats") for c in player_classes}
all_class_labels = list(class_map.keys())
has_class_bases = any(c.get("base_stats") is not None for c in player_classes)
has_recruit_data = bool(recruit_data.get("characters"))

init_slot_state()

# ---------------------------------------------------------------------------
# Sidebar: Save Slots & Backup Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Save Slots")
    slots = st.session_state["profiles"]
    slot_ids = list(slots.keys())
    active_sid = st.session_state["active_profile_id"]

    chosen_sid = st.selectbox(
        "Active Save Slot",
        options=slot_ids,
        index=slot_ids.index(active_sid),
        format_func=lambda s: f"{slots[s]['name']} ({len(slots[s]['characters'])} units)",
        key="slot_selector",
    )
    if chosen_sid != active_sid:
        st.session_state["active_profile_id"] = chosen_sid
        st.session_state["ui_rev"] += 1
        st.rerun()

    active_sid = st.session_state["active_profile_id"]
    active_slot = slots[active_sid]
    rev = st.session_state["ui_rev"]
    tracked_units = active_slot["characters"]

    m_units, m_slots = st.columns(2)
    m_units.metric("Tracked Units", len(tracked_units))
    m_slots.metric("Save Slots", len(slots))
    render_save_status_badge()

    with st.expander(f"Tracked Roster ({len(tracked_units)})", expanded=bool(tracked_units)):
        if not tracked_units:
            step_3 = (
                "3. Click **Download Backup** below before closing the tab."
                if IS_RENDER
                else "3. Everything stays saved in `profiles.json` on your PC."
            )
            st.markdown(
                "**How Save Slots work:**\n"
                "1. Pick a character and click **+ Track in Save Slot**.\n"
                "2. All edits to their chapter, classes, and stats auto-save.\n"
                f"{step_3}"
            )
        else:
            st.caption("Click any unit below to jump to them:")
            for s_cid, s_data in tracked_units.items():
                c_obj = char_by_id.get(s_cid)
                if not c_obj:
                    continue
                lv_info = s_data.get("current_level", s_data.get("target_level", "?"))
                ch_info = s_data.get("recruit_chapter", "")
                ch_tag = f"Ch.{ch_info} " if ch_info else ""
                sched = s_data.get("schedule", [])
                end_cls = sched[-1]["class"] if sched else "—"
                btn_lbl = f"{c_obj['name']} · {ch_tag}Lv.{lv_info} ({end_cls})"
                if st.button(btn_lbl, key=f"jump_{active_sid}_{s_cid}", use_container_width=True):
                    if c_obj["is_npc"]:
                        st.session_state["sim_npc"] = True
                    st.session_state["selected_char_label"] = f"{c_obj['name']} ({c_obj['faction']})"
                    st.rerun()

    with st.expander("Backup & Restore File", expanded=IS_RENDER):
        st.download_button(
            "Download Backup (All Save Slots)",
            data=json.dumps({"version": 1, "profiles": slots}, indent=2),
            file_name="fe3h_save_slots.json",
            mime="application/json",
            type="primary" if (IS_RENDER and st.session_state["unsaved_changes"] > 0) else "secondary",
            on_click=mark_backup_downloaded,
            use_container_width=True,
        )
        st.download_button(
            f"Download Only '{active_slot['name']}'",
            data=json.dumps({"version": 1, "profile_id": active_sid, "profile": active_slot}, indent=2),
            file_name=f"{slugify_id(active_slot['name'])}.json",
            mime="application/json",
            on_click=mark_backup_downloaded,
            use_container_width=True,
        )

        st.divider()
        uploaded = st.file_uploader("Restore from Backup File (.json)", type=["json"], key="slot_json_upload")
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            sig = file_signature(uploaded.name, raw_bytes)
            if st.session_state.get("last_import_sig") != sig:
                try:
                    imported = parse_imported_slots(raw_bytes)
                    slots.update(imported)
                    total_imp = sum(len(v["characters"]) for v in imported.values())
                    st.session_state["active_profile_id"] = next(iter(imported))
                    st.session_state["last_import_sig"] = sig
                    st.session_state["unsaved_changes"] = 0
                    st.session_state["last_backup_at"] = f"Restored at {now_clock()}"
                    st.session_state["ui_rev"] += 1
                    persist_slots_to_disk(slots)
                    st.success(f"Restored {len(imported)} Save Slot(s) ({total_imp} units).")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not read backup file: {exc}")

    with st.expander("Manage Save Slots", expanded=False):
        new_name = st.text_input("New Save Slot name", placeholder="e.g. Crimson Flower Maddening", key="new_slot_name")
        if st.button("Create Save Slot", use_container_width=True):
            label = new_name.strip() or f"Save Slot {len(slots) + 1}"
            new_id = unique_slot_id(label, slots)
            slots[new_id] = {"name": label, "game": "three-houses", "updated_at": now_iso(), "characters": {}}
            st.session_state["active_profile_id"] = new_id
            st.session_state["ui_rev"] += 1
            record_change()
            st.rerun()

        st.divider()
        rename_val = st.text_input("Rename current slot", value=active_slot["name"], key=f"rename_{active_sid}_{rev}")
        if st.button("Rename", use_container_width=True) and rename_val.strip():
            active_slot["name"] = rename_val.strip()
            active_slot["updated_at"] = now_iso()
            record_change()
            st.rerun()

        d1, d2 = st.columns(2)
        with d1:
            if st.button("Duplicate", use_container_width=True):
                dup_name = f"{active_slot['name']} (Copy)"
                dup_id = unique_slot_id(dup_name, slots)
                slots[dup_id] = json.loads(json.dumps(active_slot))
                slots[dup_id]["name"] = dup_name
                slots[dup_id]["updated_at"] = now_iso()
                st.session_state["active_profile_id"] = dup_id
                st.session_state["ui_rev"] += 1
                record_change()
                st.rerun()
        with d2:
            if st.button("Delete", use_container_width=True, disabled=len(slots) <= 1):
                del slots[active_sid]
                st.session_state["active_profile_id"] = next(iter(slots))
                st.session_state["ui_rev"] += 1
                record_change()
                st.rerun()

active_sid = st.session_state["active_profile_id"]
active_slot = st.session_state["profiles"][active_sid]
rev = st.session_state["ui_rev"]

# ---------------------------------------------------------------------------
# Header & Tabs
# ---------------------------------------------------------------------------
st.title("Fire Emblem: Three Houses — Stats & Growths Explorer")
if not has_recruit_data:
    st.error(
        "Missing `dataset/three_houses_recruitment.json` — run "
        "`python update_recruitment_dataset.py` (and commit it for Render) to enable chapter recruitment."
    )
if IS_RENDER and st.session_state["unsaved_changes"] > 0:
    st.warning(
        f"**{active_slot['name']}** ({len(active_slot['characters'])} tracked) — "
        f"**{st.session_state['unsaved_changes']} unsaved edit(s)** since last download. "
        "Open the sidebar and click **Download Backup** before closing."
    )

tab_sim, tab_rng, tab_rec, tab_chars, tab_classes = st.tabs(
    ["Progression Simulator", "RNG Check & Bell Curves", "Recruitment", "Characters", "Classes"]
)

# ---------------------------------------------------------------------------
# TAB 1: Progression Simulator
# ---------------------------------------------------------------------------
with tab_sim:
    col_ctrl, col_chart = st.columns([1.08, 2.22], gap="large")

    with col_ctrl:
        st.subheader("Character & Recruitment")
        include_npcs = st.checkbox("Include NPCs", value=False, key="sim_npc")
        selectable_chars = [c for c in characters if include_npcs or not c["is_npc"]]
        char_map = {f"{c['name']} ({c['faction']})": c for c in selectable_chars}
        if st.session_state.get("selected_char_label") not in char_map:
            st.session_state["selected_char_label"] = next(iter(char_map))
        char = char_map[st.selectbox("Character", list(char_map.keys()), key="selected_char_label")]
        cid = char["id"]

        saved_char = active_slot["characters"].get(cid)
        is_tracked = saved_char is not None
        meta_build = meta_data.get("builds", {}).get(cid)

        rec_options = get_recruitment_options(cid, recruit_data)
        rec_meta = recruit_data.get("characters", {}).get(cid, {})
        is_in_house_ch1 = rec_meta.get("in_house_chapter") == 1
        rec_chapters = [o["chapter"] for o in rec_options]

        default_rec_ch = saved_char.get("recruit_chapter") if is_tracked else None
        if default_rec_ch not in rec_chapters:
            default_rec_ch = rec_chapters[0]

        chosen_rec_ch = st.selectbox(
            "Recruitment Chapter",
            options=rec_chapters,
            index=rec_chapters.index(default_rec_ch),
            format_func=lambda ch: format_rec_option(
                next(o for o in rec_options if o["chapter"] == ch), is_in_house_ch1
            ),
            disabled=len(rec_options) == 1 or not has_recruit_data,
            key=f"rec_ch_{active_sid}_{cid}_{rev}",
        )
        rec_opt = next(o for o in rec_options if o["chapter"] == chosen_rec_ch)
        recruit_level = rec_opt["level"]
        recruit_class = rec_opt["class"]

        if rec_opt.get("note"):
            st.caption(rec_opt["note"])

        if rec_opt.get("aptitude", False):
            apply_aptitude = st.checkbox(
                "Apply Aptitude (+20% to all growths)",
                value=bool(saved_char.get("apply_aptitude", True)) if is_tracked else True,
                key=f"apt_{active_sid}_{cid}_{rev}",
            )
        else:
            apply_aptitude = False
        apt_bonus = 20 if apply_aptitude else 0

        recruit_stats = compute_recruitment_stats(
            char, rec_opt, stat_keys, enemy_growth_map, player_base_map, apply_aptitude=apply_aptitude
        )

        if is_tracked:
            st.success(f"🟢 **Tracked in {active_slot['name']}** — edits auto-save.")
            stop_tracking_clicked = st.button("Stop Tracking (Reset to Meta)", use_container_width=True, key="btn_reset_sim")
            track_sim_clicked = False
        else:
            st.info(f"Browsing **{char['name']}** (not in *{active_slot['name']}* yet).")
            track_sim_clicked = st.button("+ Track in Save Slot", type="primary", use_container_width=True, key="btn_save_sim")
            stop_tracking_clicked = False

        if stop_tracking_clicked:
            del active_slot["characters"][cid]
            active_slot["updated_at"] = now_iso()
            record_change()
            st.session_state["ui_rev"] += 1
            st.rerun()

        min_target_lv = min(99, max(2, recruit_level + 1))
        default_target = max(min_target_lv, min(99, int(saved_char.get("target_level", 40)) if is_tracked else 40))

        s1, s2 = st.columns(2)
        with s1:
            target_level = st.slider(
                "Target Level",
                min_value=min_target_lv,
                max_value=99,
                value=default_target,
                key=f"target_lv_{active_sid}_{cid}_{min_target_lv}_{rev}",
            )
            apply_cert_mins = st.checkbox(
                "Apply certification minimums",
                value=bool(saved_char.get("apply_cert_mins", has_class_bases)) if is_tracked else has_class_bases,
                disabled=not has_class_bases,
                key=f"cert_{active_sid}_{cid}_{rev}",
            )
        with s2:
            apply_caps = st.checkbox(
                "Cap at Max Stats",
                value=bool(saved_char.get("apply_caps", True)) if is_tracked else True,
                key=f"caps_{active_sid}_{cid}_{rev}",
            )
            use_theme_bg = st.checkbox("Faction theme color", value=True, key="use_theme_bg")

        source_build = saved_char if is_tracked else meta_build
        if source_build and source_build.get("schedule"):
            default_rows = [
                {
                    "From Level": s["from"],
                    "To Level": s["to"],
                    "Class": to_label(class_map, all_class_labels, s["class"], s["tier"]),
                }
                for s in source_build["schedule"]
            ]
        else:
            default_rows = [
                {"From Level": 1, "To Level": 4, "Class": find_class_label(all_class_labels, "Noble")},
                {"From Level": 5, "To Level": 9, "Class": find_class_label(all_class_labels, "Fighter")},
                {"From Level": 10, "To Level": 19, "Class": find_class_label(all_class_labels, "Brigand")},
                {"From Level": 20, "To Level": 29, "Class": find_class_label(all_class_labels, "Wyvern Rider")},
                {"From Level": 30, "To Level": 99, "Class": find_class_label(all_class_labels, "Wyvern Lord")},
            ]

        raw_dips_default = source_build.get("extra_certifications", []) if source_build else []
        default_dips = [
            {"Level": d["level"], "Class": to_label(class_map, all_class_labels, d["class"], d["tier"])}
            for d in raw_dips_default
        ]

        st.markdown("#### Class Schedule")
        if recruit_level > 1:
            st.caption(f"Levels below **Lv. {recruit_level}** are auto-leveled as **{recruit_class['name']}**.")
        else:
            st.caption("Edit any level range freely (e.g., Brigand 10–12, Archer 13–19).")

        edited_schedule = st.data_editor(
            pd.DataFrame(default_rows),
            num_rows="dynamic",
            hide_index=True,
            use_container_width=True,
            key=f"class_schedule_{active_sid}_{cid}_{rev}",
            column_config={
                "From Level": st.column_config.NumberColumn("From Lv.", min_value=1, max_value=99, step=1, required=True),
                "To Level": st.column_config.NumberColumn("To Lv.", min_value=1, max_value=99, step=1, required=True),
                "Class": st.column_config.SelectboxColumn("Class", options=all_class_labels, required=True),
            },
        )

        st.markdown("#### Exam-Only Dips (Boost Without Staying)")
        dips_df_init = (
            pd.DataFrame(default_dips)
            if default_dips
            else pd.DataFrame({"Level": pd.Series(dtype="int"), "Class": pd.Series(dtype="str")})
        )
        edited_dips = st.data_editor(
            dips_df_init,
            num_rows="dynamic",
            hide_index=True,
            use_container_width=True,
            key=f"cert_dips_{active_sid}_{cid}_{rev}",
            column_config={
                "Level": st.column_config.NumberColumn("Level", min_value=1, max_value=99, step=1, required=True),
                "Class": st.column_config.SelectboxColumn("Class", options=all_class_labels, required=True),
            },
        )

        segments, level_map, gaps = parse_schedule(edited_schedule, class_map, target_level, start_level=recruit_level)
        if gaps:
            st.warning(f"No class set for level(s) {gaps[0]}–{gaps[-1]} ({len(gaps)} total); carried over nearest class.")

        raw_all_dips = extract_raw_dips(edited_dips, class_map)
        extra_certs = {lv: cls_list for lv, cls_list in raw_all_dips.items() if lv >= recruit_level}

        prog_df, snapshots_df, boosts_log = simulate_progression(
            char,
            recruit_stats,
            recruit_level,
            recruit_class,
            level_map,
            extra_certs,
            stat_keys,
            target_level,
            apply_caps,
            apply_cert_mins,
            aptitude_bonus=apt_bonus,
        )

        auto_milestones = {recruit_level, 5, 10, 20, 30, target_level} & set(range(recruit_level, target_level + 1))
        for b in boosts_log:
            if recruit_level <= b["Level"] <= target_level:
                auto_milestones.add(b["Level"])
        include_swap_bounds = st.checkbox("Include every class-change level as a layer", value=False)
        if include_swap_bounds:
            for seg in segments:
                if recruit_level <= seg["start"] <= target_level:
                    auto_milestones.add(seg["start"])

        selected_milestones = st.multiselect(
            "Milestone layers shown on chart",
            options=list(range(recruit_level, target_level + 1)),
            default=sorted(auto_milestones),
            key=f"milestones_{active_sid}_{cid}_{recruit_level}_{target_level}_{int(include_swap_bounds)}_{rev}",
        ) or [recruit_level, target_level]

    theme = FACTION_THEMES.get(char["faction"], DEFAULT_THEME)
    active_segs = [seg for seg in segments if seg["end"] >= recruit_level and seg["start"] <= target_level]
    path_summary = " → ".join(
        f"{seg['class']['name']} ({max(seg['start'], recruit_level)}–{min(seg['end'], target_level)})"
        for seg in active_segs
    )
    if recruit_level > 1:
        path_summary = f"[Auto Ch.{chosen_rec_ch} Lv.{recruit_level} {recruit_class['name']}] → " + path_summary

    with col_chart:
        st.caption(f"**Save Slot:** {active_slot['name']} · **Path:** {path_summary}")
        st.plotly_chart(
            build_layered_area_chart(
                snapshots_df,
                stat_display_names,
                selected_milestones,
                f"{char['name']} Avg. Stats (from Ch. {chosen_rec_ch}, Lv. {recruit_level})",
                theme,
                use_theme_bg=use_theme_bg,
            ),
            use_container_width=True,
        )

        if recruit_level > 1:
            join_line = " · ".join(f"**{STAT_LABELS[s]}** {recruit_stats[s]}" for s in stat_keys)
            st.info(
                f"**Exact Recruitment Stats — Ch. {chosen_rec_ch}, Lv. {recruit_level} "
                f"{recruit_class['name']}** (naked):  \n{join_line}"
            )

        final_row, base_row = prog_df.iloc[-1], prog_df.iloc[0]
        for col, label in zip(st.columns(len(stat_keys)), stat_display_names):
            col.metric(label, f"{final_row[label]:.1f}", f"+{round(final_row[label] - base_row[label], 1):.1f}")

        if boosts_log:
            with st.expander("Permanent Stat Boosts from Certifications", expanded=True):
                for b in boosts_log:
                    deltas = ", ".join(f"{k} +{v:.1f}" for k, v in b["Boosts"].items())
                    st.write(f"- **Lv. {b['Level']} {b['Class']} ({b['Type']}):** {deltas}")

        if meta_build:
            with st.expander(f"Recommended Meta Build: {meta_build['archetype']}", expanded=not is_tracked):
                st.write(meta_build["why"])
                active_names = {seg["class"]["name"] for seg in active_segs}
                active_names.update(
                    c["name"] for lv, cl in extra_certs.items() if recruit_level <= lv <= target_level for c in cl
                )
                notes = [f"- **{k}:** {v}" for k, v in meta_data.get("key_masteries", {}).items() if k in active_names]
                if notes:
                    st.markdown("**Key Masteries / Arts in your active path:**\n" + "\n".join(notes))

        dip_tips = meta_data.get("certification_dip_tips", [])
        if dip_tips:
            with st.expander("General Certification Dip Tips", expanded=False):
                for tip in dip_tips:
                    st.write(f"- {tip}")

    st.divider()
    sub_eff, sub_lvl = st.tabs(["Effective Growth Rates", "Level-by-Level Explorer"])

    with sub_eff:
        eff_rows, hover_rows = [], []
        base_g_row = {"Stage": f"Base Only — {char['name']}" + (" (+Aptitude)" if apt_bonus else "")}
        base_hover = []
        for s in stat_keys:
            g = (char["growths"].get(s) or 0) + apt_bonus
            base_g_row[STAT_LABELS[s]] = g
            base_hover.append(f"Base: {g}%")
        base_g_row["Total %"] = sum((char["growths"].get(s) or 0) + apt_bonus for s in stat_keys)
        eff_rows.append(base_g_row)
        hover_rows.append(base_hover)

        for seg in active_segs:
            row_g = {"Stage": f"Lv. {max(seg['start'], recruit_level)}–{min(seg['end'], target_level)}: {seg['class']['name']}"}
            h_row, total = [], 0
            for s in stat_keys:
                bg = (char["growths"].get(s) or 0) + apt_bonus
                mg = seg["class"]["growth_modifiers"].get(s) or 0
                eg = bg + mg
                row_g[STAT_LABELS[s]] = eg
                h_row.append(f"{bg}% base {'+' if mg >= 0 else ''}{mg}% class = {eg}%")
                total += eg
            row_g["Total %"] = total
            eff_rows.append(row_g)
            hover_rows.append(h_row)

        eff_df = pd.DataFrame(eff_rows)
        z_eff = eff_df[stat_display_names].to_numpy(dtype=float)
        fig_eff = go.Figure(
            data=go.Heatmap(
                z=z_eff,
                x=stat_display_names,
                y=eff_df["Stage"],
                colorscale=[[0, theme[1]], [0.5, theme[0]], [1, theme[2]]],
                text=z_eff.astype(int),
                texttemplate="%{text}%",
                customdata=hover_rows,
                hovertemplate="<b>%{y}</b><br>%{x}: %{customdata}<extra></extra>",
            )
        )
        fig_eff.update_layout(
            title=f"{char['name']} — Effective Growth Rates by Schedule Segment",
            height=max(300, len(eff_df) * 44 + 100),
            yaxis=dict(autorange="reversed"),
            margin=dict(t=45, b=30, l=20, r=20),
        )
        st.plotly_chart(fig_eff, use_container_width=True)
        st.dataframe(eff_df, use_container_width=True, hide_index=True)

    with sub_lvl:
        sl_col, cap_col = st.columns([3, 1])
        with sl_col:
            inspect_lv = st.slider(
                "Slide to inspect level",
                min_value=recruit_level,
                max_value=target_level,
                value=min(max(recruit_level, 20), target_level),
                key=f"inspect_lv_{cid}_{recruit_level}_{target_level}",
            )
        with cap_col:
            show_max_cap = st.checkbox("Show Max Stat cap ceiling", value=True)

        snap_row = prog_df[prog_df["Level"] == inspect_lv].iloc[0]
        join_row = prog_df.iloc[0]
        bg_hex, dark_hex, light_hex = theme
        fig_snap = go.Figure()

        if show_max_cap:
            cap_vals = [float(char["max_stats"].get(s) or 0) for s in stat_keys]
            fig_snap.add_trace(
                go.Scatter(
                    x=stat_display_names,
                    y=cap_vals,
                    name="Max Stat Cap",
                    mode="lines+markers",
                    line=dict(color="rgba(255,255,255,0.65)", width=2, dash="dot"),
                    marker=dict(size=5),
                    hovertemplate="Max Cap %{x}: %{y:.0f}<extra></extra>",
                )
            )
        snap_vals = [float(snap_row[d]) for d in stat_display_names]
        fig_snap.add_trace(
            go.Scatter(
                x=stat_display_names,
                y=snap_vals,
                name=f"Lv. {inspect_lv} ({snap_row['Class']})",
                mode="lines+markers+text",
                fill="tozeroy",
                fillcolor=light_hex,
                line=dict(color="white", width=2),
                text=[f"{v:.1f}" for v in snap_vals],
                textposition="top center",
                textfont=dict(size=11, color="white"),
            )
        )
        fig_snap.add_trace(
            go.Scatter(
                x=stat_display_names,
                y=[float(join_row[d]) for d in stat_display_names],
                name=f"Lv. {recruit_level} Join Base",
                mode="lines",
                fill="tozeroy",
                fillcolor=dark_hex,
                line=dict(color=dark_hex, width=1.5),
            )
        )
        y_ceil = max(max(snap_vals), max(float(char["max_stats"].get(s) or 0) for s in stat_keys) if show_max_cap else 0)
        bg_c = bg_hex if use_theme_bg else "#1e222a"
        fig_snap.update_layout(
            title=dict(text=f"{char['name']} — Level {inspect_lv} ({snap_row['Class']})", x=0.5, font=dict(color="white")),
            paper_bgcolor=bg_c,
            plot_bgcolor=bg_c,
            font=dict(color="white"),
            height=400,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            yaxis=dict(range=[0, max(10, round(y_ceil * 1.15))], gridcolor="rgba(255,255,255,0.22)"),
            xaxis=dict(showgrid=False),
            margin=dict(t=75, b=35, l=45, r=30),
        )
        st.plotly_chart(fig_snap, use_container_width=True)

        if snap_row["Cert Boost"]:
            st.info(f"**Certification Boost at Lv. {inspect_lv}:** {snap_row['Cert Boost']}")

        def highlight_row(row):
            if row["Level"] == inspect_lv:
                return [f"background-color: {bg_hex}; color: white; font-weight: bold"] * len(row)
            return [""] * len(row)

        st.dataframe(
            prog_df.style.apply(highlight_row, axis=1).format({col: "{:.1f}" for col in stat_display_names}),
            use_container_width=True,
            hide_index=True,
        )

# ---------------------------------------------------------------------------
# TAB 2: RNG Check & Bell Curves
# ---------------------------------------------------------------------------
with tab_rng:
    st.subheader(f"RNG Check & Bell Curves — {char['name']}")
    st.caption(
        f"Save Slot: **{active_slot['name']}** · Recruited: **Ch. {chosen_rec_ch} (Lv. {recruit_level} {recruit_class['name']})** · "
        "Variance starts at **0** at recruitment. Remove equipped class bonuses, battalions, and items before entering stats."
    )

    dist_history = compute_stat_distributions(
        char, recruit_stats, recruit_level, recruit_class, level_map, extra_certs,
        stat_keys, target_level, apply_caps, apply_cert_mins, aptitude_bonus=apt_bonus,
    )

    default_check_lv = (
        min(max(recruit_level, int(saved_char.get("current_level", recruit_level))), target_level)
        if is_tracked
        else min(max(recruit_level, 20), target_level)
    )

    r_lv_col, r_info_col, r_track_col = st.columns([1.3, 2.1, 1.0])
    with r_lv_col:
        check_lv = st.slider(
            "Your character's current level",
            min_value=recruit_level,
            max_value=target_level,
            value=default_check_lv,
            key=f"rng_lv_{active_sid}_{cid}_{recruit_level}_{target_level}_{rev}",
        )
    dist_at_lv = dist_history[check_lv]

    with r_info_col:
        rolled = check_lv - recruit_level
        if is_tracked:
            st.success(f"🟢 **Tracked in {active_slot['name']}** · Lv. {check_lv} ({rolled} level-up(s) since Ch. {chosen_rec_ch}).")
        else:
            st.info(f"**Lv. {check_lv} ({level_map[check_lv]['name']})** · {rolled} level-up(s) since Ch. {chosen_rec_ch}.")
    with r_track_col:
        st.write("")
        track_rng_clicked = (
            False if is_tracked else st.button("+ Track in Save Slot", type="primary", use_container_width=True, key="btn_save_rng")
        )

    st.markdown("#### Enter Your Actual Stats")
    saved_actuals = (
        saved_char.get("actual_stats", {})
        if (
            is_tracked
            and int(saved_char.get("current_level", -1)) == check_lv
            and int(saved_char.get("recruit_chapter", rec_chapters[0])) == chosen_rec_ch
        )
        else {}
    )

    actuals: dict[str, int] = {}
    for col, s in zip(st.columns(5) + st.columns(4), stat_keys):
        mean_val = dist_at_lv[s]["mean"]
        init_stat = int(saved_actuals[s]) if s in saved_actuals else int(round(mean_val))
        with col:
            actuals[s] = st.number_input(
                f"{STAT_LABELS[s]} (avg {mean_val:.1f})",
                min_value=0,
                max_value=150,
                value=init_stat,
                step=1,
                key=f"actual_{active_sid}_{cid}_{chosen_rec_ch}_{check_lv}_{s}_{rev}",
            )

    current_entry = {
        "recruit_chapter": int(chosen_rec_ch),
        "apply_aptitude": bool(apply_aptitude),
        "target_level": int(target_level),
        "current_level": int(check_lv),
        "apply_caps": bool(apply_caps),
        "apply_cert_mins": bool(apply_cert_mins),
        "schedule": serialize_schedule(edited_schedule, class_map),
        "extra_certifications": serialize_dips(edited_dips, class_map),
        "actual_stats": {s: int(v) for s, v in actuals.items()},
    }

    if track_sim_clicked or track_rng_clicked:
        save_unit_to_slot(active_sid, cid, current_entry)
        st.toast(f"Added {char['name']} (Ch. {chosen_rec_ch}, Lv. {check_lv}) to {active_slot['name']}!")
        st.session_state["ui_rev"] += 1
        st.rerun()
    elif is_tracked and saved_char != current_entry:
        save_unit_to_slot(active_sid, cid, current_entry)

    total_actual = sum(actuals.values())
    total_dist = convolve_pmfs([dist_at_lv[s]["pmf"] for s in stat_keys])
    evaluations = [evaluate_rng_entry(STAT_LABELS[s], actuals[s], dist_at_lv[s]) for s in stat_keys]
    total_eval = evaluate_rng_entry("TOTAL (All Stats)", total_actual, total_dist)
    all_evaluations = evaluations + [total_eval]

    st.markdown("#### Overall Summary (All Stats Combined)")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Rating", f"{total_eval['actual']}", f"{total_eval['diff']:+.1f} vs avg ({total_eval['mean']:.1f})")
    k2.metric("Z-Score", f"{total_eval['z']:+.2f}σ", f"±1σ = {total_eval['std']:.2f}")
    k3.metric("±3σ Range (~99.7%)", f"{max(0, total_eval['mean'] - 3 * total_eval['std']):.1f} – {total_eval['mean'] + 3 * total_eval['std']:.1f}")
    k4.metric("Rarity", total_eval["rarity"])
    k5.metric("Overall Verdict", total_eval["verdict"])

    rng_df = pd.DataFrame(
        [
            {
                "Stat": ev["label"],
                "You": ev["actual"],
                "Expected Avg": round(ev["mean"], 2),
                "Diff": round(ev["diff"], 2),
                "Std Dev (σ)": round(ev["std"], 2),
                "±1σ Range": f"{max(0, ev['mean'] - ev['std']):.1f} – {ev['mean'] + ev['std']:.1f}",
                "±2σ Range": f"{max(0, ev['mean'] - 2 * ev['std']):.1f} – {ev['mean'] + 2 * ev['std']:.1f}",
                "±3σ Range": f"{max(0, ev['mean'] - 3 * ev['std']):.1f} – {ev['mean'] + 3 * ev['std']:.1f}",
                "Z-Score": round(ev["z"], 2),
                "Chance ≤ You": f"{ev['p_le'] * 100:.2f}%",
                "Chance ≥ You": f"{ev['p_ge'] * 100:.2f}%",
                "Exact Hit": f"{ev['p_eq'] * 100:.2f}%",
                "Rarity": ev["rarity"],
                "Verdict": ev["verdict"],
            }
            for ev in all_evaluations
        ]
    )
    verdict_colors = {ev["label"]: ev["color"] for ev in all_evaluations}

    def style_rng_table(row):
        styles = (
            ["font-weight: bold; background-color: rgba(255,255,255,0.08)"] * len(row)
            if row["Stat"] == "TOTAL (All Stats)"
            else [""] * len(row)
        )
        styles[rng_df.columns.get_loc("Verdict")] += f"; color: {verdict_colors.get(row['Stat'], 'white')}; font-weight: bold"
        return styles

    st.dataframe(
        rng_df.style.apply(style_rng_table, axis=1).format(
            {"Expected Avg": "{:.2f}", "Diff": "{:+.2f}", "Std Dev (σ)": "{:.2f}", "Z-Score": "{:+.2f}"}
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.plotly_chart(
        build_zscore_bar_fig(all_evaluations, f"{char['name']} — RNG Rating (Z-Score) by Stat & Total at Lv. {check_lv}"),
        use_container_width=True,
    )

    with st.expander("How RNG Rating, Z-Score & ±1σ / ±2σ / ±3σ Work", expanded=False):
        st.markdown(
            "**Z-Score:** `Z = (Actual − μ) / σ` (how many standard deviations away from exact average).\n\n"
            "- **±1σ:** ~68.3% of runs · **±2σ:** ~95.4% · **±3σ:** ~99.7%.\n"
            "- **Auto-leveling:** levels before recruitment are deterministic (`σ = 0`).\n"
            "- **TOTAL:** exact discrete convolution of all 9 independent stat distributions."
        )
        st.dataframe(
            pd.DataFrame(RNG_TIER_GUIDE, columns=["Z-Score Range", "Verdict", "Meaning / Approx. Rarity"]),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()
    bell_view = st.radio(
        "Visualization View",
        [
            "All Stats (Total) Bell Curve",
            "Single Stat Bell Curve",
            "3×3 Bell Curve Grid",
            "Single Stat Variance Over Levels",
            "3×3 All Stats Variance Over Levels",
        ],
        horizontal=True,
    )

    if bell_view == "All Stats (Total) Bell Curve":
        st.plotly_chart(
            build_bell_curve_fig(
                total_dist,
                total_actual,
                "Total Stat Points",
                f"{char['name']} — Total Bell Curve at Lv. {check_lv} (since Ch. {chosen_rec_ch} join)",
                theme,
            ),
            use_container_width=True,
        )
    elif bell_view == "Single Stat Bell Curve":
        chosen_disp = st.selectbox("Select stat", stat_display_names, key="bell_stat_select")
        idx = stat_display_names.index(chosen_disp)
        ev, d = evaluations[idx], dist_at_lv[stat_keys[idx]]
        st.plotly_chart(
            build_bell_curve_fig(
                d, ev["actual"], chosen_disp,
                f"{char['name']} — {chosen_disp} Distribution at Lv. {check_lv} (μ = {ev['mean']:.2f}, σ = {ev['std']:.2f})",
                theme,
            ),
            use_container_width=True,
        )
    elif bell_view == "3×3 Bell Curve Grid":
        st.plotly_chart(build_bell_grid_fig(dist_at_lv, actuals, stat_keys, theme), use_container_width=True)
    elif bell_view == "Single Stat Variance Over Levels":
        band_disp = st.selectbox("Select stat", ["Total (All Stats)"] + stat_display_names, key="band_stat_select")
        band_key = "__total__" if band_disp == "Total (All Stats)" else stat_keys[stat_display_names.index(band_disp)]
        band_actual = total_actual if band_key == "__total__" else actuals[band_key]
        st.plotly_chart(
            build_variance_band_fig(
                dist_history, band_key, stat_keys, char, apply_caps, recruit_level, target_level, check_lv, band_actual, theme
            ),
            use_container_width=True,
        )
    else:
        st.plotly_chart(
            build_variance_grid_fig(dist_history, actuals, stat_keys, char, apply_caps, recruit_level, target_level, check_lv, theme),
            use_container_width=True,
        )

# ---------------------------------------------------------------------------
# TAB 3: Recruitment Calendar & Auto-Level Planner
# ---------------------------------------------------------------------------
with tab_rec:
    render_recruitment_tab(
        characters=characters,
        recruit_data=recruit_data,
        meta_data=meta_data,
        class_map=class_map,
        all_class_labels=all_class_labels,
        enemy_growth_map=enemy_growth_map,
        player_base_map=player_base_map,
        stat_keys=stat_keys,
        stat_display_names=stat_display_names,
        active_char_id=cid,
        apply_caps=apply_caps,
        apply_cert_mins=apply_cert_mins,
    )

# ---------------------------------------------------------------------------
# TAB 4: Characters Explorer
# ---------------------------------------------------------------------------
with tab_chars:
    st.subheader("Compare & Sort Characters")
    c1, c2, c3, c4 = st.columns([1.2, 1.4, 1, 0.8])
    with c1:
        metric_label = st.selectbox("Dataset", ["Growth Rates (%)", "Base Stats", "Maximum Stats"])
        metric_key = {"Growth Rates (%)": "growths", "Base Stats": "base_stats", "Maximum Stats": "max_stats"}[metric_label]
    with c2:
        all_factions = sorted({c["faction"] for c in characters})
        selected_factions = st.multiselect("Factions", all_factions, default=all_factions)
    with c3:
        sort_col = st.selectbox("Sort by", ["Total"] + stat_display_names)
    with c4:
        ascending = st.checkbox("Ascending", value=False, key="char_asc")
        hide_npcs = st.checkbox("Hide NPCs", value=True, key="char_hide_npc")

    char_df = build_characters_df(characters, stat_keys, metric_key)
    char_df = char_df[char_df["Faction"].isin(selected_factions)]
    if hide_npcs:
        char_df = char_df[~char_df["NPC"]]
    char_df = char_df.sort_values(sort_col, ascending=ascending).reset_index(drop=True)
    st.dataframe(char_df, use_container_width=True, hide_index=True)

    if not char_df.empty:
        v1, v2 = st.columns([2, 1])
        with v1:
            char_viz = st.radio("Chart View", ["Heatmap (All Stats)", "Bar Chart (Selected Stat)"], horizontal=True, key="char_viz")
        with v2:
            norm_cols = st.checkbox("Normalize colors per stat column", value=True) if char_viz == "Heatmap (All Stats)" else False
        if char_viz == "Heatmap (All Stats)":
            heat_df = char_df.copy()
            heat_df["Label"] = heat_df["Name"] + " (" + heat_df["Faction"] + ")"
            st.plotly_chart(
                render_heatmap(
                    heat_df, "Label", stat_display_names, f"Characters — {metric_label}",
                    "RdYlGn", None, norm_cols, "%" if metric_key == "growths" else "",
                ),
                use_container_width=True,
            )
        else:
            fig_c = px.bar(
                char_df.sort_values(sort_col, ascending=True),
                x=sort_col,
                y="Name",
                color="Faction",
                orientation="h",
                title=f"{metric_label} — Ranked by {sort_col}",
                height=max(420, len(char_df) * 22),
            )
            fig_c.update_layout(margin=dict(t=45, b=30, l=20, r=20), yaxis_title="")
            st.plotly_chart(fig_c, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 5: Classes Explorer
# ---------------------------------------------------------------------------
with tab_classes:
    st.subheader("Compare & Sort Classes")
    k1, k2, k3, k4, k5 = st.columns([0.9, 1.3, 1.5, 0.9, 0.7])
    with k1:
        side = st.radio("Class Table", ["Player", "Enemy"], horizontal=True)
        class_source = player_classes if side == "Player" else enemy_classes
    with k2:
        cls_metric_opts = ["Growth Modifiers (%)"] + (["Certification Base Stats"] if side == "Player" and has_class_bases else [])
        cls_metric_label = st.selectbox("Dataset", cls_metric_opts, key="cls_metric")
        cls_field = "growth_modifiers" if cls_metric_label == "Growth Modifiers (%)" else "base_stats"

    cls_df = build_classes_df(class_source, stat_keys, field=cls_field)
    all_tiers = list(dict.fromkeys(cls_df["Tier"].tolist()))
    with k3:
        selected_tiers = st.multiselect("Tiers", all_tiers, default=all_tiers)
    with k4:
        cls_sort_col = st.selectbox("Sort by", ["Total"] + stat_display_names, key="cls_sort")
    with k5:
        cls_asc = st.checkbox("Ascending", value=False, key="cls_asc")

    filtered_cls = cls_df[cls_df["Tier"].isin(selected_tiers)].sort_values(cls_sort_col, ascending=cls_asc).reset_index(drop=True)
    st.dataframe(filtered_cls, use_container_width=True, hide_index=True)

    if not filtered_cls.empty:
        cv1, cv2 = st.columns([2, 1])
        with cv1:
            viz_type = st.radio("Chart View", ["Heatmap (All Stats)", "Bar Chart (Selected Stat)"], horizontal=True, key="cls_viz")
        with cv2:
            cls_norm = (
                st.checkbox("Normalize colors per stat column", value=True, key="cls_norm")
                if (viz_type == "Heatmap (All Stats)" and cls_field == "base_stats")
                else False
            )

        plot_df = filtered_cls.copy()
        plot_df["Label"] = plot_df["Class"] + " [" + plot_df["Tier"] + "]"
        if viz_type == "Heatmap (All Stats)":
            is_growth = cls_field == "growth_modifiers"
            st.plotly_chart(
                render_heatmap(
                    plot_df, "Label", stat_display_names, f"{side} Classes — {cls_metric_label}",
                    "RdYlGn", 0 if is_growth else None, cls_norm, "%" if is_growth else "",
                ),
                use_container_width=True,
            )
        else:
            fig_k = px.bar(
                plot_df.sort_values(cls_sort_col, ascending=True),
                x=cls_sort_col,
                y="Label",
                color="Tier",
                orientation="h",
                title=f"{side} Classes — {cls_metric_label} ({cls_sort_col})",
                height=max(420, len(plot_df) * 22),
            )
            fig_k.update_layout(margin=dict(t=45, b=30, l=20, r=20), yaxis_title="")
            st.plotly_chart(fig_k, use_container_width=True)