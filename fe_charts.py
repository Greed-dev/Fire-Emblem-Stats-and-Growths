import math

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from fe_math import STAT_LABELS, evaluate_rng_entry, normal_pdf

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


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def interpolate_palette(dark_hex: str, light_hex: str, n: int) -> list[str]:
    if n <= 1:
        return [dark_hex]
    r1, g1, b1 = hex_to_rgb(dark_hex)
    r2, g2, b2 = hex_to_rgb(light_hex)
    return [
        f"rgb({round(r1 + (r2 - r1) * i / (n - 1))},"
        f"{round(g1 + (g2 - g1) * i / (n - 1))},"
        f"{round(b1 + (b2 - b1) * i / (n - 1))})"
        for i in range(n)
    ]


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
        xaxis=dict(showgrid=False, tickfont=dict(size=13, color="white"), linecolor="rgba(255,255,255,0.4)"),
        yaxis=dict(
            range=[0, max(10, round(max_y * 1.12))],
            gridcolor="rgba(255,255,255,0.22)",
            tickfont=dict(color="white"),
            zeroline=False,
        ),
        margin=dict(t=85, b=40, l=45, r=30),
    )
    return fig


def build_bell_curve_fig(
    dist: dict, actual: int, stat_label: str, title: str, theme: tuple[str, str, str]
) -> go.Figure:
    bg_hex, _, light_hex = theme
    pmf, mean, std = dist["pmf"], dist["mean"], dist["std"]
    xs = sorted(pmf.keys())
    probs_pct = [pmf[x] * 100.0 for x in xs]

    bar_colors, line_colors, line_widths = [], [], []
    for x in xs:
        if x == actual:
            bar_colors.append("#facc15")
            line_colors.append("white")
            line_widths.append(2.0)
        elif actual < mean and x <= actual:
            bar_colors.append("rgba(239,68,68,0.82)")
            line_colors.append("rgba(239,68,68,1)")
            line_widths.append(0.7)
        elif actual > mean and x >= actual:
            bar_colors.append("rgba(34,197,94,0.82)")
            line_colors.append("rgba(34,197,94,1)")
            line_widths.append(0.7)
        elif std > 1e-6 and (mean - std) <= x <= (mean + std):
            bar_colors.append(bg_hex)
            line_colors.append("rgba(255,255,255,0.45)")
            line_widths.append(0.6)
        elif std > 1e-6 and (mean - 2 * std) <= x <= (mean + 2 * std):
            bar_colors.append("rgba(148,163,184,0.52)")
            line_colors.append("rgba(255,255,255,0.22)")
            line_widths.append(0.5)
        else:
            bar_colors.append("rgba(100,116,139,0.38)")
            line_colors.append("rgba(255,255,255,0.15)")
            line_widths.append(0.4)

    fig = go.Figure()
    if std > 1e-6:
        for k, alpha in [(3, 0.06), (2, 0.08), (1, 0.11)]:
            fig.add_vrect(
                x0=max(0.0, mean - k * std),
                x1=mean + k * std,
                fillcolor=f"rgba(255,255,255,{alpha})",
                line_width=0,
            )
        for mult, txt in [(-3, "-3σ"), (-2, "-2σ"), (-1, "-1σ"), (1, "+1σ"), (2, "+2σ"), (3, "+3σ")]:
            pos = mean + mult * std
            if pos >= 0:
                fig.add_vline(
                    x=pos,
                    line_dash="dot",
                    line_color="rgba(255,255,255,0.32)",
                    line_width=1.0,
                    annotation_text=txt,
                    annotation_position="top",
                    annotation_font_size=9,
                    annotation_font_color="rgba(255,255,255,0.68)",
                )

    fig.add_trace(
        go.Bar(
            x=xs,
            y=probs_pct,
            name="Exact Chance",
            marker=dict(color=bar_colors, line=dict(color=line_colors, width=line_widths)),
            hovertemplate=f"{stat_label} = %{{x}}<br>Exact Chance: %{{y:.2f}}%<extra></extra>",
        )
    )

    if std > 1e-6:
        x_lo = max(0.0, min(xs[0], actual, mean - 3 * std) - 0.8)
        x_hi = max(xs[-1], actual, mean + 3 * std) + 0.8
        cx = [x_lo + (x_hi - x_lo) * i / 200 for i in range(201)]
        cy = [normal_pdf(v, mean, std) * 100.0 for v in cx]
        fig.add_trace(
            go.Scatter(
                x=cx,
                y=cy,
                name="Bell Curve (Normal Fit)",
                mode="lines",
                line=dict(color=light_hex, width=2.4),
                hovertemplate="Normal fit at %{x:.1f}: %{y:.2f}%<extra></extra>",
            )
        )

    fig.add_vline(
        x=mean,
        line_dash="dash",
        line_color="rgba(255,255,255,0.9)",
        line_width=1.8,
        annotation_text=f"Avg: {mean:.1f}",
        annotation_position="bottom left",
        annotation_font_color="white",
    )
    fig.add_vline(
        x=actual,
        line_dash="solid",
        line_color="#facc15",
        line_width=2.6,
        annotation_text=f"You: {actual}",
        annotation_position="bottom right",
        annotation_font_color="#facc15",
    )

    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=18)),
        height=450,
        bargap=0.14,
        xaxis=dict(title=stat_label, dtick=1 if (max(xs) - min(xs)) <= 24 else None),
        yaxis=dict(title="Probability", ticksuffix="%", rangemode="tozero"),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="center", x=0.5),
        margin=dict(t=95, b=50, l=50, r=30),
        hovermode="x unified",
    )
    return fig


def build_bell_grid_fig(
    dist_at_lv: dict[str, dict], actuals: dict[str, int], stat_keys: list[str], theme: tuple[str, str, str]
) -> go.Figure:
    bg_hex, _, light_hex = theme
    titles = []
    for s in stat_keys:
        disp = STAT_LABELS.get(s, s.upper())
        ev = evaluate_rng_entry(disp, actuals[s], dist_at_lv[s])
        titles.append(f"{disp}: {ev['actual']} vs {ev['mean']:.1f} ({ev['z']:+.1f}σ · {ev['verdict']})")

    fig = make_subplots(rows=3, cols=3, subplot_titles=titles, vertical_spacing=0.14, horizontal_spacing=0.06)

    for idx, s in enumerate(stat_keys):
        row, col = idx // 3 + 1, idx % 3 + 1
        d = dist_at_lv[s]
        pmf, mean, std, actual = d["pmf"], d["mean"], d["std"], actuals[s]

        if std > 1e-6:
            for k, alpha in [(3, 0.06), (2, 0.08), (1, 0.11)]:
                fig.add_vrect(
                    x0=max(0.0, mean - k * std),
                    x1=mean + k * std,
                    fillcolor=f"rgba(255,255,255,{alpha})",
                    line_width=0,
                    row=row,
                    col=col,
                )

        xs = sorted(pmf.keys())
        ys = [pmf[x] * 100.0 for x in xs]
        colors = []
        for x in xs:
            if x == actual:
                colors.append("#facc15")
            elif std > 1e-6 and mean - std <= x <= mean + std:
                colors.append(bg_hex)
            elif std > 1e-6 and mean - 2 * std <= x <= mean + 2 * std:
                colors.append("rgba(148,163,184,0.52)")
            else:
                colors.append("rgba(100,116,139,0.38)")

        fig.add_trace(
            go.Bar(
                x=xs,
                y=ys,
                marker_color=colors,
                showlegend=False,
                hovertemplate=f"{STAT_LABELS.get(s, s.upper())} = %{{x}}: %{{y:.2f}}%<extra></extra>",
            ),
            row=row,
            col=col,
        )

        if std > 1e-6:
            x_lo = max(0.0, min(xs[0], actual, mean - 3 * std) - 0.5)
            x_hi = max(xs[-1], actual, mean + 3 * std) + 0.5
            cx = [x_lo + (x_hi - x_lo) * i / 80 for i in range(81)]
            cy = [normal_pdf(v, mean, std) * 100.0 for v in cx]
            fig.add_trace(
                go.Scatter(
                    x=cx,
                    y=cy,
                    mode="lines",
                    line=dict(color=light_hex, width=1.8),
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=row,
                col=col,
            )

        fig.add_vline(x=mean, line_dash="dash", line_color="rgba(255,255,255,0.65)", line_width=1.2, row=row, col=col)
        fig.add_vline(x=actual, line_dash="solid", line_color="#facc15", line_width=1.8, row=row, col=col)

    fig.update_annotations(font_size=11)
    fig.update_yaxes(ticksuffix="%")
    fig.update_layout(height=800, margin=dict(t=55, b=30, l=40, r=20), bargap=0.12)
    return fig


def add_variance_band_traces(
    fig: go.Figure,
    lvs: list[int],
    means: list[float],
    stds: list[float],
    check_lv: int,
    actual_val: int,
    disp: str,
    light_hex: str,
    cap_ceiling: float | None = None,
    show_legend: bool = True,
    row: int | None = None,
    col: int | None = None,
) -> None:
    clamp_hi = (lambda v: min(v, cap_ceiling)) if cap_ceiling is not None else (lambda v: v)
    rc = {"row": row, "col": col} if row is not None else {}

    for k, alpha, lbl in [
        (3, 0.12, "±3σ (~99.7% band)"),
        (2, 0.24, "±2σ (~95.4% band)"),
        (1, 0.40, "±1σ (~68.3% band)"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=lvs,
                y=[max(0.0, m - k * s) for m, s in zip(means, stds)],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            ),
            **rc,
        )
        fig.add_trace(
            go.Scatter(
                x=lvs,
                y=[clamp_hi(m + k * s) for m, s in zip(means, stds)],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor=f"rgba(148,163,184,{alpha})",
                name=lbl,
                showlegend=show_legend,
                hoverinfo="skip",
            ),
            **rc,
        )

    fig.add_trace(
        go.Scatter(
            x=lvs,
            y=means,
            mode="lines",
            line=dict(color=light_hex, width=2.2),
            name="Exact Average",
            showlegend=show_legend,
            hovertemplate=f"{disp} Lv. %{{x}}<br>Avg: %{{y:.2f}}<extra></extra>",
        ),
        **rc,
    )
    fig.add_trace(
        go.Scatter(
            x=[check_lv],
            y=[actual_val],
            mode="markers+text" if row is None else "markers",
            marker=dict(
                color="#facc15",
                size=12 if row is None else 9,
                symbol="star",
                line=dict(color="black", width=0.8),
            ),
            text=[f"You: {actual_val}"] if row is None else None,
            textposition="top center",
            name="Your Stat",
            showlegend=show_legend,
            hovertemplate=f"Your {disp} at Lv. %{{x}}: %{{y}}<extra></extra>",
        ),
        **rc,
    )


def build_variance_band_fig(
    dist_history: dict,
    stat_key: str,
    stat_keys: list[str],
    char: dict,
    apply_caps: bool,
    recruit_level: int,
    target_level: int,
    check_lv: int,
    actual_val: int,
    theme: tuple[str, str, str],
) -> go.Figure:
    _, _, light_hex = theme
    lvs = list(range(recruit_level, target_level + 1))

    if stat_key == "__total__":
        disp = "Total (All Stats)"
        means = [sum(dist_history[lv][s]["mean"] for s in stat_keys) for lv in lvs]
        stds = [math.sqrt(sum(dist_history[lv][s]["var"] for s in stat_keys)) for lv in lvs]
        cap_ceiling = sum(float(char["max_stats"].get(s) or 0) for s in stat_keys) if apply_caps else None
    else:
        disp = STAT_LABELS.get(stat_key, stat_key.upper())
        means = [dist_history[lv][stat_key]["mean"] for lv in lvs]
        stds = [dist_history[lv][stat_key]["std"] for lv in lvs]
        cap_ceiling = float(char["max_stats"].get(stat_key) or 0) if apply_caps else None

    fig = go.Figure()
    add_variance_band_traces(
        fig, lvs, means, stds, check_lv, actual_val, disp, light_hex, cap_ceiling=cap_ceiling, show_legend=True
    )
    fig.update_layout(
        title=f"{disp} — Expected Average with ±1σ / ±2σ / ±3σ Bands (Lv. {recruit_level} → {target_level})",
        xaxis_title="Level",
        yaxis_title=disp,
        height=430,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(t=80, b=40, l=45, r=25),
    )
    return fig


def build_variance_grid_fig(
    dist_history: dict,
    actuals: dict[str, int],
    stat_keys: list[str],
    char: dict,
    apply_caps: bool,
    recruit_level: int,
    target_level: int,
    check_lv: int,
    theme: tuple[str, str, str],
) -> go.Figure:
    _, _, light_hex = theme
    lvs = list(range(recruit_level, target_level + 1))

    titles = []
    for s in stat_keys:
        disp = STAT_LABELS.get(s, s.upper())
        ev = evaluate_rng_entry(disp, actuals[s], dist_history[check_lv][s])
        titles.append(f"{disp}: {actuals[s]} vs {ev['mean']:.1f} ({ev['z']:+.1f}σ)")

    fig = make_subplots(rows=3, cols=3, subplot_titles=titles, vertical_spacing=0.12, horizontal_spacing=0.06)

    for idx, s in enumerate(stat_keys):
        row, col = idx // 3 + 1, idx % 3 + 1
        disp = STAT_LABELS.get(s, s.upper())
        means = [dist_history[lv][s]["mean"] for lv in lvs]
        stds = [dist_history[lv][s]["std"] for lv in lvs]
        cap_ceiling = float(char["max_stats"].get(s) or 0) if apply_caps else None
        add_variance_band_traces(
            fig,
            lvs,
            means,
            stds,
            check_lv,
            actuals[s],
            disp,
            light_hex,
            cap_ceiling=cap_ceiling,
            show_legend=(idx == 0),
            row=row,
            col=col,
        )

    fig.update_annotations(font_size=11)
    fig.update_layout(
        height=820,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(t=75, b=30, l=40, r=20),
    )
    return fig


def build_zscore_bar_fig(evaluations: list[dict], title: str) -> go.Figure:
    labels = [e["label"] for e in evaluations]
    zs = [e["z"] for e in evaluations]
    colors = [e["color"] for e in evaluations]
    texts = [f"{e['z']:+.2f}σ ({e['verdict']})" for e in evaluations]
    hovers = [
        (
            f"<b>{e['label']}</b><br>"
            f"You: {e['actual']} vs Avg {e['mean']:.2f} ({e['diff']:+.2f})<br>"
            f"Z-Score: {e['z']:+.2f}σ<br>Rarity: {e['rarity']}<br>Verdict: {e['verdict']}"
        )
        for e in evaluations
    ]

    span = max(3.5, max(abs(z) for z in zs) + 0.6)
    fig = go.Figure()

    for k, alpha in [(3, 0.06), (2, 0.08), (1, 0.11)]:
        fig.add_vrect(x0=-k, x1=k, fillcolor=f"rgba(255,255,255,{alpha})", line_width=0)
    for x in (-3, -2, -1, 0, 1, 2, 3):
        fig.add_vline(
            x=x,
            line_dash="solid" if x == 0 else "dot",
            line_color="rgba(255,255,255,0.6)" if x == 0 else "rgba(255,255,255,0.28)",
            line_width=1.4 if x == 0 else 1.0,
        )

    fig.add_trace(
        go.Bar(
            x=zs,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.35)", width=0.8)),
            text=texts,
            textposition="outside",
            hovertext=hovers,
            hovertemplate="%{hovertext}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis=dict(title="Z-Score (Standard Deviations from Expected Avg)", range=[-span, span], dtick=1),
        yaxis=dict(autorange="reversed"),
        height=430,
        margin=dict(t=45, b=45, l=20, r=120),
    )
    return fig


def build_when_to_recruit_fig(
    rows: list[dict],
    active_chapter: int,
    metric_label: str,
    compare_lv: int,
    theme: tuple[str, str, str],
) -> go.Figure:
    bg_hex, _, light_hex = theme
    labels = [r["Chapter"] for r in rows]
    means = [r["Mean"] for r in rows]
    stds = [r["Std"] for r in rows]
    cap_hi = rows[0].get("Cap")
    hi = (lambda v: min(v, cap_hi)) if cap_hi is not None else (lambda v: v)

    fig = go.Figure()
    for k, width, color, name in [
        (3, 2, "rgba(148,163,184,0.45)", "±3σ (~99.7%)"),
        (2, 5, "rgba(148,163,184,0.70)", "±2σ (~95.4%)"),
        (1, 10, bg_hex, "±1σ (~68.3%)"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=labels,
                y=means,
                mode="markers",
                marker=dict(size=1, color="rgba(0,0,0,0)"),
                name=name,
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=[hi(m + k * s) - m for m, s in zip(means, stds)],
                    arrayminus=[m - max(0.0, m - k * s) for m, s in zip(means, stds)],
                    thickness=width,
                    width=8 if k == 3 else 0,
                    color=color,
                ),
                hoverinfo="skip",
            )
        )

    dot_colors = ["#facc15" if r["ch_num"] == active_chapter else light_hex for r in rows]
    hovers = [
        (
            f"<b>{r['Chapter']} (joins Lv. {r['Join Lv.']} {r['Class']})</b><br>"
            f"Avg {metric_label} at Lv. {compare_lv}: {r['Mean']:.2f} (±{r['Std']:.2f})<br>"
            f"±1σ: {r['±1σ']}<br>±3σ: {r['±3σ']}"
        )
        for r in rows
    ]
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=means,
            mode="lines+markers+text",
            text=[f"{m:.1f}" for m in means],
            textposition="top center",
            line=dict(color=light_hex, width=1.8, dash="dot"),
            marker=dict(size=10, color=dot_colors, line=dict(color="black", width=1)),
            name="Expected Avg",
            hovertext=hovers,
            hovertemplate="%{hovertext}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Projected {metric_label} at Lv. {compare_lv} by Recruitment Chapter",
        xaxis_title="Recruitment Chapter (yellow dot = currently selected)",
        yaxis_title=f"{metric_label} at Lv. {compare_lv}",
        height=440,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(t=75, b=45, l=50, r=25),
    )
    return fig


def build_duel_curve_fig(
    dist_a: dict,
    dist_b: dict,
    label_a: str,
    label_b: str,
    stat_label: str,
    title: str,
    theme: tuple[str, str, str],
) -> go.Figure:
    _, _, light_hex = theme
    fig = go.Figure()

    if dist_a["std"] < 1e-6 and dist_b["std"] >= 1e-6:
        dist_a, dist_b = dist_b, dist_a
        label_a, label_b = label_b, label_a

    pmf_a, mean_a, std_a = dist_a["pmf"], dist_a["mean"], dist_a["std"]
    mean_b, std_b = dist_b["mean"], dist_b["std"]

    if std_b < 1e-6:
        b_val = round(mean_b)
        xs = sorted(pmf_a.keys())
        ys = [pmf_a[x] * 100.0 for x in xs]
        colors = [
            "rgba(34,197,94,0.82)" if x > b_val else ("#facc15" if x == b_val else "rgba(239,68,68,0.80)")
            for x in xs
        ]
        fig.add_trace(
            go.Bar(
                x=xs,
                y=ys,
                name=label_a,
                marker_color=colors,
                hovertemplate=f"{label_a}: %{{x}} ({stat_label})<br>Chance: %{{y:.2f}}%<extra></extra>",
            )
        )
        if std_a > 1e-6:
            x_lo = max(0.0, min(xs[0], b_val) - 0.8)
            x_hi = max(xs[-1], b_val) + 0.8
            cx = [x_lo + (x_hi - x_lo) * i / 180 for i in range(181)]
            cy = [normal_pdf(v, mean_a, std_a) * 100.0 for v in cx]
            fig.add_trace(
                go.Scatter(
                    x=cx,
                    y=cy,
                    mode="lines",
                    name=f"{label_a} (normal fit)",
                    line=dict(color=light_hex, width=2.2),
                    hoverinfo="skip",
                )
            )
        fig.add_vline(
            x=b_val,
            line_dash="solid",
            line_color="#38bdf8",
            line_width=3,
            annotation_text=f"{label_b}: {b_val} (Exact)",
            annotation_position="top right",
            annotation_font_color="#38bdf8",
        )
        if std_a > 1e-6:
            fig.add_vline(
                x=mean_a,
                line_dash="dash",
                line_color="rgba(255,255,255,0.85)",
                line_width=1.6,
                annotation_text=f"{label_a} avg: {mean_a:.1f}",
                annotation_position="bottom left",
            )
    else:
        for dist, lbl, fill_rgba, line_hex in [
            (dist_a, label_a, "rgba(34,197,94,0.45)", "#4ade80"),
            (dist_b, label_b, "rgba(56,189,248,0.45)", "#38bdf8"),
        ]:
            xs = sorted(dist["pmf"].keys())
            ys = [dist["pmf"][x] * 100.0 for x in xs]
            fig.add_trace(
                go.Bar(
                    x=xs,
                    y=ys,
                    name=lbl,
                    marker_color=fill_rgba,
                    hovertemplate=f"{lbl}: %{{x}}<br>Chance: %{{y:.2f}}%<extra></extra>",
                )
            )
            if dist["std"] > 1e-6:
                x_lo, x_hi = max(0.0, xs[0] - 0.8), xs[-1] + 0.8
                cx = [x_lo + (x_hi - x_lo) * i / 160 for i in range(161)]
                cy = [normal_pdf(v, dist["mean"], dist["std"]) * 100.0 for v in cx]
                fig.add_trace(
                    go.Scatter(
                        x=cx,
                        y=cy,
                        mode="lines",
                        name=f"{lbl} fit",
                        line=dict(color=line_hex, width=2.2),
                        hoverinfo="skip",
                    )
                )
            fig.add_vline(x=dist["mean"], line_dash="dash", line_color=line_hex, line_width=1.6)
        fig.update_layout(barmode="overlay")

    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=17)),
        xaxis_title=stat_label,
        yaxis=dict(title="Probability", ticksuffix="%", rangemode="tozero"),
        height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(t=80, b=45, l=50, r=25),
        hovermode="x unified",
    )
    return fig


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
            cmin, cmax = z_df[col].min(), z_df[col].max()
            span = cmax - cmin
            z_df[col] = (z_df[col] - cmin) / span if span > 0 else 0.5
        z_matrix, zmid = z_df.to_numpy(), None
    else:
        z_matrix = raw_matrix

    text_matrix = [["" if pd.isna(v) else f"{int(round(v))}{suffix}" for v in row] for row in raw_matrix]
    hover_matrix = [["N/A" if pd.isna(v) else f"{v:.0f}{suffix}" for v in row] for row in raw_matrix]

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