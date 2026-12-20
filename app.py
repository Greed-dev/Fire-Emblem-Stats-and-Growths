import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Fire Emblem: Three Houses — Stats & Growths",
    layout="wide",
)

DATA_DIR = Path(__file__).resolve().parent / "dataset"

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

# (panel_bg, darkest_hex_lv1, lightest_hex_max)
FACTION_THEMES = {
    "Black Eagles": ("#d64949", "#4f0c0f", "#ffe3e3"),
    "Blue Lions": ("#4c82d6", "#0e2a6e", "#e0edff"),
    "Golden Deer": ("#cfa024", "#664a04", "#fff5cc"),
    "You and the Enigmatic Girl": ("#589c80", "#143d2e", "#dcf7ec"),
    "Church of Seiros": ("#568b7b", "#183d32", "#ddf2ec"),
    "Knights of Seiros": ("#68788a", "#202c38", "#e3eaf2"),
    "DLC Exclusive": ("#7b5ea3", "#2b1747", "#eee1fa"),
}
DEFAULT_THEME = ("#4e7a8c", "#162d38", "#dcf0f7")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def interpolate_palette(dark_hex: str, light_hex: str, n: int) -> list[str]:
    if n <= 1:
        return [dark_hex]
    r1, g1, b1 = hex_to_rgb(dark_hex)
    r2, g2, b2 = hex_to_rgb(light_hex)
    colors = []
    for i in range(n):
        t = i / (n - 1)
        r = round(r1 + (r2 - r1) * t)
        g = round(g1 + (g2 - g1) * t)
        b = round(b1 + (b2 - b1) * t)
        colors.append(f"rgb({r},{g},{b})")
    return colors


@st.cache_data
def load_data():
    chars_raw = json.loads((DATA_DIR / "three_houses_characters.json").read_text(encoding="utf-8"))
    classes_raw = json.loads((DATA_DIR / "three_houses_classes.json").read_text(encoding="utf-8"))
    meta_path = DATA_DIR / "three_houses_meta_builds.json"
    meta_raw = (
        json.loads(meta_path.read_text(encoding="utf-8"))
        if meta_path.exists()
        else {"builds": {}, "key_masteries": {}, "certification_dip_tips": []}
    )
    return (
        chars_raw["stat_keys"],
        chars_raw["characters"],
        classes_raw["player"],
        classes_raw["enemy"],
        meta_raw,
    )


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
    df: pd.DataFrame, class_map: dict[str, dict], target_level: int
) -> tuple[list[dict], dict[int, dict], list[int]]:
    segments = []
    for _, row in df.iterrows():
        if pd.isna(row.get("From Level")) or pd.isna(row.get("To Level")) or pd.isna(row.get("Class")):
            continue
        start_lv = max(1, min(99, int(row["From Level"])))
        end_lv = max(1, min(99, int(row["To Level"])))
        if end_lv < start_lv:
            start_lv, end_lv = end_lv, start_lv
        lbl = str(row["Class"])
        if lbl not in class_map:
            continue
        segments.append({
            "start": start_lv,
            "end": end_lv,
            "label": lbl,
            "class": class_map[lbl],
        })

    if not segments:
        fallback_lbl = next(iter(class_map.keys()))
        segments = [{"start": 1, "end": target_level, "label": fallback_lbl, "class": class_map[fallback_lbl]}]

    # Later rows win on overlapping level ranges
    explicit_map: dict[int, dict] = {}
    for seg in segments:
        for lv in range(seg["start"], seg["end"] + 1):
            explicit_map[lv] = seg["class"]

    level_map: dict[int, dict] = {}
    gaps: list[int] = []
    last_cls = segments[0]["class"]
    for lv in range(1, target_level + 1):
        if lv in explicit_map:
            last_cls = explicit_map[lv]
        else:
            gaps.append(lv)
        level_map[lv] = last_cls

    return sorted(segments, key=lambda s: (s["start"], s["end"])), level_map, gaps


def simulate_progression(
    char: dict,
    level_map: dict[int, dict],
    extra_certs: dict[int, list[dict]],
    stat_keys: list[str],
    target_level: int,
    apply_caps: bool,
    apply_cert_mins: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    current = {s: float(char["base_stats"].get(s) or 0) for s in stat_keys}
    max_stats = {s: float(char["max_stats"].get(s) or 999) for s in stat_keys}
    char_growths = {s: float(char["growths"].get(s) or 0) for s in stat_keys}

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

    rows = []
    snapshots = []
    boosts_log = []
    prev_cls = None
    snap_order = 0

    for lv in range(1, target_level + 1):
        active_cls = level_map[lv]
        pre_row = snapshot_dict(
            f"LVL {lv} Stats" if lv == 1 else f"LVL {lv} Avg",
            lv,
            snap_order,
            active_cls["name"],
            active_cls["tier"],
        )
        snap_order += 1

        lv_notes: list[str] = []
        boosted = False
        if lv > 1 and prev_cls and (active_cls["name"], active_cls["tier"]) != (prev_cls["name"], prev_cls["tier"]):
            boosted = apply_floor(active_cls, lv, "Class Change", boosts_log, lv_notes) or boosted
        for dip_cls in extra_certs.get(lv, []):
            boosted = apply_floor(dip_cls, lv, "Exam Dip", boosts_log, lv_notes) or boosted

        if boosted:
            snapshots.append(pre_row)
            post_snap = snapshot_dict(f"LVL {lv} Boost", lv, snap_order, active_cls["name"], active_cls["tier"])
            snap_order += 1
            snapshots.append(post_snap)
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


def build_layered_area_chart(
    snapshots_df: pd.DataFrame,
    stat_display_names: list[str],
    milestones: list[int],
    title: str,
    theme: tuple[str, str, str],
    use_theme_bg: bool = True,
) -> go.Figure:
    bg_hex, dark_hex, light_hex = theme
    sub = snapshots_df[snapshots_df["Level"].isin(set(milestones))].sort_values(["Level", "Order"])
    palette = interpolate_palette(dark_hex, light_hex, len(sub))

    fig = go.Figure()
    max_y = 0.0

    # Highest level / post-boost renders first (back); Lv. 1 renders last (front)
    for (_, row), color in reversed(list(zip(sub.iterrows(), palette))):
        y_vals = [float(row[s]) for s in stat_display_names]
        max_y = max(max_y, max(y_vals))
        is_boost = "Boost" in row["Label"]
        line_color = "#111111" if is_boost and use_theme_bg else color
        fill_color = "#222222" if is_boost and use_theme_bg else color

        fig.add_trace(
            go.Scatter(
                x=stat_display_names,
                y=y_vals,
                name=row["Label"],
                mode="lines",
                fill="tozeroy",
                fillcolor=fill_color,
                line=dict(color=line_color, width=1.6),
                hovertemplate=f"<b>{row['Label']} ({row['Class']})</b><br>%{{x}}: %{{y:.1f}}<extra></extra>",
            )
        )

    bg_color = bg_hex if use_theme_bg else "#1e222a"
    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=20, color="white")),
        paper_bgcolor=bg_color,
        plot_bgcolor=bg_color,
        font=dict(color="white"),
        height=470,
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color="white"),
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(
            showgrid=False,
            tickfont=dict(size=13, color="white"),
            linecolor="rgba(255,255,255,0.4)",
        ),
        yaxis=dict(
            range=[0, max(10, round(max_y * 1.12))],
            gridcolor="rgba(255,255,255,0.22)",
            tickfont=dict(color="white"),
            zeroline=False,
        ),
        margin=dict(t=85, b=40, l=45, r=30),
    )
    return fig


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


def render_heatmap(
    df: pd.DataFrame,
    row_label_col: str,
    stat_cols: list[str],
    title: str,
    colorscale: str = "RdYlGn",
    zmid: float | None = 0,
    normalize_cols: bool = False,
    suffix: str = "",
) -> go.Figure:
    raw_df = df[stat_cols].astype(float)
    raw_matrix = raw_df.to_numpy()

    if normalize_cols and len(df) > 1:
        z_df = raw_df.copy()
        for col in stat_cols:
            cmin = z_df[col].min()
            cmax = z_df[col].max()
            span = cmax - cmin
            z_df[col] = (z_df[col] - cmin) / span if span > 0 else 0.5
        z_matrix = z_df.to_numpy()
        zmid = None
    else:
        z_matrix = raw_matrix

    text_matrix = [
        ["" if pd.isna(v) else f"{int(round(v))}{suffix}" for v in row]
        for row in raw_matrix
    ]
    hover_matrix = [
        ["N/A" if pd.isna(v) else f"{v:.0f}{suffix}" for v in row]
        for row in raw_matrix
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_matrix,
            x=stat_cols,
            y=df[row_label_col],
            colorscale=colorscale,
            zmid=zmid,
            text=text_matrix,
            texttemplate="%{text}",
            customdata=hover_matrix,
            hovertemplate="%{y}<br>%{x}: %{customdata}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        height=max(460, len(df) * 24),
        yaxis=dict(autorange="reversed"),
        margin=dict(t=45, b=30, l=20, r=20),
    )
    return fig


# ---------------------------------------------------------------------------
# Load Data & Header
# ---------------------------------------------------------------------------
stat_keys, characters, player_classes, enemy_classes, meta_data = load_data()
stat_display_names = [STAT_LABELS.get(s, s.upper()) for s in stat_keys]
class_map = {class_label(c): c for c in player_classes}
all_class_labels = list(class_map.keys())
has_class_bases = any(c.get("base_stats") is not None for c in player_classes)

st.title("Fire Emblem: Three Houses — Stats & Growths Explorer")

tab_sim, tab_chars, tab_classes = st.tabs(
    ["Progression Simulator", "Characters", "Classes"]
)

# ---------------------------------------------------------------------------
# TAB 1: Progression Simulator
# ---------------------------------------------------------------------------
with tab_sim:
    col_ctrl, col_chart = st.columns([1.08, 2.22], gap="large")

    with col_ctrl:
        st.subheader("Character & Settings")
        include_npcs = st.checkbox("Include NPCs", value=False, key="sim_npc")
        selectable_chars = [c for c in characters if include_npcs or not c["is_npc"]]
        char_map = {f"{c['name']} ({c['faction']})": c for c in selectable_chars}
        char = char_map[st.selectbox("Character", list(char_map.keys()))]

        s1, s2 = st.columns(2)
        with s1:
            target_level = st.slider("Target Level", min_value=2, max_value=99, value=40)
            apply_cert_mins = st.checkbox(
                "Apply certification minimums (Boosts)",
                value=has_class_bases,
                disabled=not has_class_bases,
                help="Raises stats permanently to a class's minimum base when certifying. Run update_datasets.py to enable if greyed out.",
            )
        with s2:
            apply_caps = st.checkbox("Cap at Max Stats", value=True)
            use_theme_bg = st.checkbox("Faction theme color", value=True)

        meta_build = meta_data.get("builds", {}).get(char["id"])

        if meta_build:
            default_rows = [
                {
                    "From Level": s["from"],
                    "To Level": s["to"],
                    "Class": to_label(class_map, all_class_labels, s["class"], s["tier"]),
                }
                for s in meta_build["schedule"]
            ]
            default_dips = [
                {
                    "Level": d["level"],
                    "Class": to_label(class_map, all_class_labels, d["class"], d["tier"]),
                }
                for d in meta_build.get("extra_certifications", [])
            ]
        else:
            default_rows = [
                {"From Level": 1, "To Level": 4, "Class": find_class_label(all_class_labels, "Noble")},
                {"From Level": 5, "To Level": 9, "Class": find_class_label(all_class_labels, "Fighter")},
                {"From Level": 10, "To Level": 19, "Class": find_class_label(all_class_labels, "Brigand")},
                {"From Level": 20, "To Level": 29, "Class": find_class_label(all_class_labels, "Wyvern Rider")},
                {"From Level": 30, "To Level": 99, "Class": find_class_label(all_class_labels, "Wyvern Lord")},
            ]
            default_dips = []

        st.markdown("#### Class Schedule")
        st.caption("Edit any level range freely (e.g., Brigand 10–12, Archer 13–19). Click `+` below to add rows.")
        edited_schedule = st.data_editor(
            pd.DataFrame(default_rows),
            num_rows="dynamic",
            hide_index=True,
            use_container_width=True,
            key=f"class_schedule_{char['id']}",
            column_config={
                "From Level": st.column_config.NumberColumn("From Lv.", min_value=1, max_value=99, step=1, required=True),
                "To Level": st.column_config.NumberColumn("To Lv.", min_value=1, max_value=99, step=1, required=True),
                "Class": st.column_config.SelectboxColumn("Class", options=all_class_labels, required=True),
            },
        )

        st.markdown("#### Exam-Only Dips (Boost Without Staying)")
        st.caption("Pass an exam purely for permanent minimum-stat boosts (e.g., Armored Knight Lv. 10, Warlock Lv. 20).")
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
            key=f"cert_dips_{char['id']}",
            column_config={
                "Level": st.column_config.NumberColumn("Level", min_value=1, max_value=99, step=1, required=True),
                "Class": st.column_config.SelectboxColumn("Class", options=all_class_labels, required=True),
            },
        )

        segments, level_map, gaps = parse_schedule(edited_schedule, class_map, target_level)
        if gaps:
            st.warning(
                f"No class set for level(s) {gaps[0]}–{gaps[-1]} ({len(gaps)} total); "
                "carried over the nearest assigned class."
            )

        extra_certs: dict[int, list[dict]] = {}
        for _, r in edited_dips.iterrows():
            if pd.isna(r.get("Level")) or pd.isna(r.get("Class")):
                continue
            lbl = str(r["Class"])
            if lbl in class_map:
                extra_certs.setdefault(max(1, min(99, int(r["Level"]))), []).append(class_map[lbl])

        # Compute simulation early so boost levels can be auto-included as chart layers
        prog_df, snapshots_df, boosts_log = simulate_progression(
            char, level_map, extra_certs, stat_keys, target_level, apply_caps, apply_cert_mins
        )

        auto_milestones = {1, 5, 10, 20, 30, target_level} & set(range(1, target_level + 1))
        for b in boosts_log:
            if 1 <= b["Level"] <= target_level:
                auto_milestones.add(b["Level"])

        include_swap_bounds = st.checkbox("Include every class-change level as a layer", value=False)
        if include_swap_bounds:
            for seg in segments:
                if 1 <= seg["start"] <= target_level:
                    auto_milestones.add(seg["start"])

        selected_milestones = st.multiselect(
            "Milestone layers shown on chart",
            options=list(range(1, target_level + 1)),
            default=sorted(auto_milestones),
            key=f"milestones_{char['id']}_{target_level}_{int(include_swap_bounds)}",
        )
        if not selected_milestones:
            selected_milestones = [1, target_level]

    theme = FACTION_THEMES.get(char["faction"], DEFAULT_THEME)

    with col_chart:
        path_summary = " → ".join(
            f"{seg['class']['name']} ({seg['start']}–{min(seg['end'], target_level)})"
            for seg in segments
            if seg["start"] <= target_level
        )
        st.caption(f"**Path:** {path_summary}")

        area_fig = build_layered_area_chart(
            snapshots_df,
            stat_display_names,
            selected_milestones,
            title=f"{char['name']} Avg. Stats",
            theme=theme,
            use_theme_bg=use_theme_bg,
        )
        st.plotly_chart(area_fig, use_container_width=True)

        final_row = prog_df.iloc[-1]
        base_row = prog_df.iloc[0]
        metric_cols = st.columns(len(stat_keys))
        for col, label in zip(metric_cols, stat_display_names):
            delta = round(final_row[label] - base_row[label], 1)
            col.metric(label, f"{final_row[label]:.1f}", f"+{delta:.1f}")

        if boosts_log:
            with st.expander("Permanent Stat Boosts from Certifications", expanded=True):
                for b in boosts_log:
                    deltas = ", ".join(f"{k} +{v:.1f}" for k, v in b["Boosts"].items())
                    st.write(f"- **Lv. {b['Level']} {b['Class']} ({b['Type']}):** {deltas}")

        if meta_build:
            with st.expander(f"Recommended Meta Build: {meta_build['archetype']}", expanded=True):
                st.write(meta_build["why"])
                active_names = {seg["class"]["name"] for seg in segments if seg["start"] <= target_level}
                active_names.update(
                    cls_obj["name"]
                    for lv, cls_list in extra_certs.items()
                    if lv <= target_level
                    for cls_obj in cls_list
                )
                notes = [
                    f"- **{k}:** {v}"
                    for k, v in meta_data.get("key_masteries", {}).items()
                    if k in active_names
                ]
                if notes:
                    st.markdown("**Key Masteries / Arts in your active path:**\n" + "\n".join(notes))

        dip_tips = meta_data.get("certification_dip_tips", [])
        if dip_tips:
            with st.expander("General Certification Dip Tips", expanded=False):
                for tip in dip_tips:
                    st.write(f"- {tip}")

    st.divider()

    sub_eff, sub_lvl = st.tabs(["Effective Growth Rates", "Level-by-Level Explorer"])

    # --- Effective Growth Rates Heatmap ---
    with sub_eff:
        eff_rows = []
        hover_rows = []

        base_row_g = {"Stage": f"Base Only — {char['name']}"}
        base_hover = []
        base_total = 0
        for s in stat_keys:
            disp = STAT_LABELS.get(s, s.upper())
            g = char["growths"].get(s) or 0
            base_row_g[disp] = g
            base_hover.append(f"Base: {g}%")
            base_total += g
        base_row_g["Total %"] = base_total
        eff_rows.append(base_row_g)
        hover_rows.append(base_hover)

        for seg in segments:
            if seg["start"] > target_level:
                continue
            seg_end = min(seg["end"], target_level)
            row_g = {"Stage": f"Lv. {seg['start']}–{seg_end}: {seg['class']['name']}"}
            h_row = []
            total = 0
            for s in stat_keys:
                disp = STAT_LABELS.get(s, s.upper())
                base_g = char["growths"].get(s) or 0
                mod_g = seg["class"]["growth_modifiers"].get(s) or 0
                eff_g = base_g + mod_g
                row_g[disp] = eff_g
                sign = "+" if mod_g >= 0 else ""
                h_row.append(f"{base_g}% base {sign}{mod_g}% class = {eff_g}%")
                total += eff_g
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

    # --- Level-by-Level Slider + Snapshot Chart + Table ---
    with sub_lvl:
        sl_col, cap_col = st.columns([3, 1])
        with sl_col:
            inspect_lv = st.slider(
                "Slide to inspect level",
                min_value=1,
                max_value=target_level,
                value=min(20, target_level),
            )
        with cap_col:
            show_max_cap = st.checkbox("Show Max Stat cap ceiling", value=True)

        snap_row = prog_df[prog_df["Level"] == inspect_lv].iloc[0]
        lv1_row = prog_df.iloc[0]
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
                hovertemplate=f"Lv. {inspect_lv} %{{x}}: %{{y:.1f}}<extra></extra>",
            )
        )

        base_vals = [float(lv1_row[d]) for d in stat_display_names]
        fig_snap.add_trace(
            go.Scatter(
                x=stat_display_names,
                y=base_vals,
                name="Lv. 1 Base",
                mode="lines",
                fill="tozeroy",
                fillcolor=dark_hex,
                line=dict(color=dark_hex, width=1.5),
                hovertemplate="Lv. 1 Base %{x}: %{y:.1f}<extra></extra>",
            )
        )

        y_ceiling = max(
            max(snap_vals),
            max([float(char["max_stats"].get(s) or 0) for s in stat_keys]) if show_max_cap else 0,
        )
        bg_c = bg_hex if use_theme_bg else "#1e222a"
        fig_snap.update_layout(
            title=dict(
                text=f"{char['name']} — Level {inspect_lv} ({snap_row['Class']})",
                x=0.5,
                font=dict(color="white"),
            ),
            paper_bgcolor=bg_c,
            plot_bgcolor=bg_c,
            font=dict(color="white"),
            height=400,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            yaxis=dict(range=[0, max(10, round(y_ceiling * 1.15))], gridcolor="rgba(255,255,255,0.22)"),
            xaxis=dict(showgrid=False),
            margin=dict(t=75, b=35, l=45, r=30),
        )
        st.plotly_chart(fig_snap, use_container_width=True)

        if snap_row["Cert Boost"]:
            st.info(f"**Certification Boost at Lv. {inspect_lv}:** {snap_row['Cert Boost']}")

        def highlight_selected(row):
            if row["Level"] == inspect_lv:
                return [f"background-color: {bg_hex}; color: white; font-weight: bold"] * len(row)
            return [""] * len(row)

        styled = prog_df.style.apply(highlight_selected, axis=1).format(
            {col: "{:.1f}" for col in stat_display_names}
        )
        st.dataframe(styled, use_container_width=True, hide_index=True)

    st.caption(
        "Average math: level L → L+1 adds `(character_growth + class_growth_modifier) / 100`. "
        "Class certification minimums are applied permanently at class change / exam dip levels (equipped class stat bonuses are not included)."
    )

# ---------------------------------------------------------------------------
# TAB 2: Characters Explorer (Heatmap + Bar Chart + Table)
# ---------------------------------------------------------------------------
with tab_chars:
    st.subheader("Compare & Sort Characters")

    c1, c2, c3, c4 = st.columns([1.2, 1.4, 1, 0.8])
    with c1:
        metric_label = st.selectbox("Dataset", ["Growth Rates (%)", "Base Stats", "Maximum Stats"])
        metric_key = {
            "Growth Rates (%)": "growths",
            "Base Stats": "base_stats",
            "Maximum Stats": "max_stats",
        }[metric_label]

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
            char_viz = st.radio(
                "Chart View",
                ["Heatmap (All Stats)", "Bar Chart (Selected Stat)"],
                horizontal=True,
                key="char_viz",
            )
        with v2:
            norm_cols = False
            if char_viz == "Heatmap (All Stats)":
                norm_cols = st.checkbox(
                    "Normalize colors per stat column",
                    value=True,
                    help="Scales each stat's color from min to max independently so high HP doesn't wash out other stats. Cell numbers stay exact.",
                )

        if char_viz == "Heatmap (All Stats)":
            heat_df = char_df.copy()
            heat_df["Label"] = heat_df["Name"] + " (" + heat_df["Faction"] + ")"
            suffix = "%" if metric_key == "growths" else ""
            fig_ch = render_heatmap(
                heat_df,
                row_label_col="Label",
                stat_cols=stat_display_names,
                title=f"Characters — {metric_label}",
                colorscale="RdYlGn",
                zmid=None,
                normalize_cols=norm_cols,
                suffix=suffix,
            )
            st.plotly_chart(fig_ch, use_container_width=True)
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
# TAB 3: Classes Explorer (Growth Modifiers + Certification Bases)
# ---------------------------------------------------------------------------
with tab_classes:
    st.subheader("Compare & Sort Classes")

    k1, k2, k3, k4, k5 = st.columns([0.9, 1.3, 1.5, 0.9, 0.7])
    with k1:
        side = st.radio("Class Table", ["Player", "Enemy"], horizontal=True)
        class_source = player_classes if side == "Player" else enemy_classes

    with k2:
        cls_metric_opts = ["Growth Modifiers (%)"]
        if side == "Player" and has_class_bases:
            cls_metric_opts.append("Certification Base Stats")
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

    if cls_field == "base_stats":
        st.caption("Showing classes with verified certification minimum base stats (5 unobtainable Enemy/NPC classes omitted).")

    filtered_cls = cls_df[cls_df["Tier"].isin(selected_tiers)]
    filtered_cls = filtered_cls.sort_values(cls_sort_col, ascending=cls_asc).reset_index(drop=True)

    st.dataframe(filtered_cls, use_container_width=True, hide_index=True)

    if not filtered_cls.empty:
        cv1, cv2 = st.columns([2, 1])
        with cv1:
            viz_type = st.radio(
                "Chart View",
                ["Heatmap (All Stats)", "Bar Chart (Selected Stat)"],
                horizontal=True,
                key="cls_viz",
            )
        with cv2:
            cls_norm = False
            if viz_type == "Heatmap (All Stats)" and cls_field == "base_stats":
                cls_norm = st.checkbox("Normalize colors per stat column", value=True, key="cls_norm")

        plot_df = filtered_cls.copy()
        plot_df["Label"] = plot_df["Class"] + " [" + plot_df["Tier"] + "]"

        if viz_type == "Heatmap (All Stats)":
            is_growth = cls_field == "growth_modifiers"
            fig_h = render_heatmap(
                plot_df,
                row_label_col="Label",
                stat_cols=stat_display_names,
                title=f"{side} Classes — {cls_metric_label}",
                colorscale="RdYlGn",
                zmid=0 if is_growth else None,
                normalize_cols=cls_norm,
                suffix="%" if is_growth else "",
            )
            st.plotly_chart(fig_h, use_container_width=True)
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