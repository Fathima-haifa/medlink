"""Custom design system, CSS, SVG icons, and Plotly styling for MedLink."""

from __future__ import annotations

import html
import streamlit as st

PALETTE = {
    "bg": "#FAF6F0",
    "surface": "#FFFFFF",
    "sidebar": "#F3ECE1",
    "teal": "#0F5C5C",
    "teal_soft": "#E3F0EE",
    "coral": "#FF6B57",
    "coral_soft": "#FFEAE6",
    "yellow": "#F6B93B",
    "yellow_soft": "#FEF5DF",
    "green": "#3DAA7D",
    "green_soft": "#E5F6EE",
    "sky": "#DCEFF5",
    "ink": "#1C2B2D",
    "muted": "#5C6F72",
    "border": "#E8E0D5",
}

RISK_COLORS = {
    "Critical": PALETTE["coral"],
    "High": PALETTE["yellow"],
    "Medium": PALETTE["teal"],
    "Safe": PALETTE["green"],
}

FAVICON_SVG = (
    "data:image/svg+xml,"
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'>"
    "<rect width='64' height='64' rx='16' fill='%230F5C5C'/>"
    "<path d='M20 32h24M32 20v24' stroke='%23FAF6F0' stroke-width='7' stroke-linecap='round'/>"
    "<circle cx='46' cy='18' r='7' fill='%23FF6B57'/>"
    "</svg>"
)

LOGO_SVG = (
    '<svg width="38" height="38" viewBox="0 0 44 44" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect width="44" height="44" rx="12" fill="#0F5C5C"/>'
    '<circle cx="15.5" cy="22" r="6" stroke="#FAF6F0" stroke-width="2.6"/>'
    '<circle cx="28.5" cy="22" r="6" stroke="#DCEFF5" stroke-width="2.6"/>'
    '<path d="M19.5 22H24.5" stroke="#FF6B57" stroke-width="3" stroke-linecap="round"/>'
    '<circle cx="34" cy="11" r="4" fill="#FF6B57"/>'
    '</svg>'
)


def render_html(raw_html: str) -> None:
    """Render HTML cleanly in Streamlit without CommonMark indented-code or blank-line traps."""
    cleaned = "\n".join(line.strip() for line in raw_html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def inject_custom_css() -> None:
    """Inject MedLink's custom Google Fonts, palette, and component styling."""
    render_html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700&family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&display=swap');

        /* Hide default Streamlit chrome */
        #MainMenu,
        header[data-testid="stHeader"],
        footer,
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        .stDeployButton {
            display: none !important;
            visibility: hidden !important;
        }

        html, body, .stApp {
            background-color: #FAF6F0 !important;
            color: #1C2B2D !important;
            font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        }

        .block-container {
            max-width: 1280px !important;
            padding-top: 1.4rem !important;
            padding-bottom: 3rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
        }

        section[data-testid="stSidebar"] {
            background-color: #F3ECE1 !important;
            border-right: 1px solid #E8E0D5 !important;
        }

        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.5rem !important;
        }

        h1, h2, h3, .med-serif {
            font-family: 'Fraunces', Georgia, serif !important;
            color: #0F5C5C !important;
            letter-spacing: -0.015em;
        }

        h1 { font-size: 2.05rem !important; font-weight: 600 !important; }
        h2 { font-size: 1.45rem !important; font-weight: 600 !important; }
        h3 { font-size: 1.15rem !important; font-weight: 600 !important; }

        p, li, label, .stMarkdown {
            color: #1C2B2D;
            line-height: 1.55;
        }

        /* Branded top bar */
        .medlink-topbar {
            background: #FFFFFF;
            border: 1px solid #E8E0D5;
            border-radius: 14px;
            padding: 0.9rem 1.35rem;
            margin-bottom: 1.25rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 1rem;
            box-shadow: 0 4px 18px rgba(15, 92, 92, 0.05);
        }

        .medlink-brand {
            display: flex;
            align-items: center;
            gap: 0.85rem;
        }

        .medlink-title {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.55rem;
            font-weight: 700;
            color: #0F5C5C;
            line-height: 1.1;
            margin: 0;
        }

        .medlink-tagline {
            font-size: 0.88rem;
            color: #5C6F72;
            margin: 0.15rem 0 0 0;
        }

        .medlink-session-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.55rem;
            background: #DCEFF5;
            color: #0F5C5C;
            padding: 0.45rem 0.9rem;
            border-radius: 999px;
            font-size: 0.86rem;
            font-weight: 600;
        }

        /* Cards */
        .med-card {
            background: #FFFFFF;
            border: 1px solid #E8E0D5;
            border-radius: 14px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 4px 16px rgba(15, 92, 92, 0.045);
            transition: transform 0.18s ease, box-shadow 0.18s ease;
        }

        .med-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 24px rgba(15, 92, 92, 0.085);
        }

        .risk-Critical { border-left: 5px solid #FF6B57 !important; }
        .risk-High { border-left: 5px solid #F6B93B !important; }
        .risk-Medium { border-left: 5px solid #0F5C5C !important; }
        .risk-Safe { border-left: 5px solid #3DAA7D !important; }

        .med-sky-panel {
            background: #DCEFF5;
            border: 1px solid rgba(15, 92, 92, 0.14);
            border-radius: 14px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1rem;
        }

        .med-hero-stat {
            background: #FFFFFF;
            border: 1px solid #E8E0D5;
            border-left: 6px solid #FF6B57;
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
            box-shadow: 0 6px 22px rgba(15, 92, 92, 0.06);
            margin-bottom: 1rem;
        }

        .med-hero-number {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 2.3rem;
            font-weight: 700;
            color: #0F5C5C;
            line-height: 1.12;
            margin: 0.15rem 0;
        }

        .med-kpi-card {
            background: #FFFFFF;
            border: 1px solid #E8E0D5;
            border-radius: 14px;
            padding: 1rem 1.15rem;
            box-shadow: 0 3px 14px rgba(15, 92, 92, 0.04);
            transition: transform 0.16s ease;
        }

        .med-kpi-card:hover {
            transform: translateY(-2px);
        }

        .med-kpi-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #5C6F72;
            font-weight: 600;
        }

        .med-kpi-value {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.75rem;
            font-weight: 700;
            color: #0F5C5C;
            margin: 0.25rem 0 0.15rem 0;
        }

        .med-kpi-sub {
            font-size: 0.84rem;
            color: #5C6F72;
        }

        /* Status pills */
        .med-pill {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.01em;
            vertical-align: middle;
        }

        .pill-critical { background: #FFEAE6; color: #B83322; }
        .pill-high, .pill-low { background: #FEF5DF; color: #9A6700; }
        .pill-expiring { background: #FFE8D9; color: #A64415; }
        .pill-medium { background: #E3F0EE; color: #0F5C5C; }
        .pill-safe { background: #E5F6EE; color: #216E4E; }
        .pill-sky { background: #DCEFF5; color: #0F5C5C; }

        /* Horizontal navigation radio styled like warm pill tabs */
        div[data-testid="stRadio"] > div[role="radiogroup"] {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            background: #F3ECE1;
            padding: 0.42rem;
            border-radius: 14px;
            border: 1px solid #E8E0D5;
            margin-bottom: 1rem;
        }

        div[data-testid="stRadio"] > div[role="radiogroup"] > label {
            background: transparent;
            border-radius: 10px;
            padding: 0.48rem 0.95rem;
            margin: 0 !important;
            cursor: pointer;
            font-weight: 600;
            color: #5C6F72;
            transition: all 0.16s ease;
        }

        div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {
            background: #0F5C5C !important;
            color: #FFFFFF !important;
        }

        div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) p {
            color: #FFFFFF !important;
        }

        div[data-testid="stRadio"] > div[role="radiogroup"] > label > div:first-child {
            display: none !important;
        }

        /* Clean custom HTML table for My Clinic */
        .med-table-wrap {
            background: #FFFFFF;
            border: 1px solid #E8E0D5;
            border-radius: 14px;
            overflow-x: auto;
            box-shadow: 0 4px 16px rgba(15, 92, 92, 0.045);
            margin-bottom: 1.2rem;
        }

        table.med-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.92rem;
        }

        table.med-table th {
            background: #F7F2EA;
            color: #0F5C5C;
            font-weight: 700;
            text-align: left;
            padding: 0.78rem 1rem;
            border-bottom: 1px solid #E8E0D5;
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }

        table.med-table td {
            padding: 0.72rem 1rem;
            border-bottom: 1px solid #F1EAE0;
            color: #1C2B2D;
            vertical-align: middle;
        }

        table.med-table tr:last-child td {
            border-bottom: none;
        }

        table.med-table tr:hover td {
            background: #FAF6F0;
        }

        .med-flow-bar {
            background: #FFFFFF;
            border: 1px solid #E8E0D5;
            border-radius: 14px;
            padding: 0.75rem 1.1rem;
            margin-bottom: 1rem;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.5rem;
            font-size: 0.88rem;
            color: #1C2B2D;
        }

        .med-step-num {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 22px;
            height: 22px;
            border-radius: 999px;
            background: #0F5C5C;
            color: #FFFFFF;
            font-size: 0.76rem;
            font-weight: 700;
            margin-right: 0.35rem;
        }

        /* Chart human sentence caption */
        .med-chart-lead {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.08rem;
            font-weight: 500;
            color: #0F5C5C;
            margin: 0.4rem 0 0.35rem 0;
        }

        .med-muted {
            color: #5C6F72;
            font-size: 0.9rem;
        }

        /* Friendly empty state */
        .med-empty-state {
            background: #FFFFFF;
            border: 1px dashed #CBD5D0;
            border-radius: 14px;
            padding: 2rem 1.5rem;
            text-align: center;
            color: #5C6F72;
            margin: 0.75rem 0;
        }

        .med-empty-title {
            font-family: 'Fraunces', Georgia, serif;
            color: #0F5C5C;
            font-size: 1.12rem;
            font-weight: 600;
            margin-bottom: 0.3rem;
        }

        /* Buttons */
        .stButton > button {
            border-radius: 10px !important;
            font-weight: 600 !important;
            font-family: 'DM Sans', sans-serif !important;
            transition: all 0.16s ease !important;
            padding: 0.45rem 1rem !important;
        }

        .stButton > button[kind="primary"] {
            background-color: #FF6B57 !important;
            border-color: #FF6B57 !important;
            color: #FFFFFF !important;
        }

        .stButton > button[kind="primary"]:hover {
            background-color: #EB5743 !important;
            border-color: #EB5743 !important;
            transform: translateY(-1px);
        }

        .stButton > button[kind="secondary"] {
            background-color: #FFFFFF !important;
            border: 1.5px solid #0F5C5C !important;
            color: #0F5C5C !important;
        }

        .stButton > button[kind="secondary"]:hover {
            background-color: #E3F0EE !important;
        }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.45rem;
            background: #F3ECE1;
            padding: 0.38rem;
            border-radius: 14px;
            border: 1px solid #E8E0D5;
        }

        .stTabs [data-baseweb="tab"] {
            border-radius: 10px !important;
            padding: 0.5rem 1rem !important;
            font-weight: 600 !important;
            color: #5C6F72 !important;
            background: transparent !important;
        }

        .stTabs [aria-selected="true"] {
            background: #0F5C5C !important;
            color: #FFFFFF !important;
        }

        .stTabs [data-baseweb="tab-highlight"] {
            display: none !important;
        }

        /* Dataframes */
        [data-testid="stDataFrame"] {
            border-radius: 14px;
            overflow: hidden;
            border: 1px solid #E8E0D5;
        }
        </style>
        """
    )


def pill_html(label: str, kind: str = "medium") -> str:
    """Return HTML for a color-coded status pill."""
    safe_label = html.escape(str(label))
    cls_map = {
        "Critical": "pill-critical",
        "High": "pill-high",
        "Low": "pill-low",
        "Expiring": "pill-expiring",
        "Medium": "pill-medium",
        "Safe": "pill-safe",
        "sky": "pill-sky",
        "critical": "pill-critical",
        "high": "pill-high",
        "low": "pill-low",
        "expiring": "pill-expiring",
        "medium": "pill-medium",
        "safe": "pill-safe",
    }
    cls = cls_map.get(kind, "pill-sky")
    return f'<span class="med-pill {cls}">{safe_label}</span>'


def render_topbar(facility_name: str, facility_type: str, urgent_alerts: int) -> None:
    """Render MedLink's branded header bar."""
    alert_pill = (
        pill_html(f"{urgent_alerts} urgent alerts", "Critical")
        if urgent_alerts > 0
        else pill_html("Network stable", "Safe")
    )
    render_html(
        f"""
        <div class="medlink-topbar">
          <div class="medlink-brand">
            {LOGO_SVG}
            <div>
              <div class="medlink-title">MedLink</div>
              <div class="medlink-tagline">No clinic left empty-handed</div>
            </div>
          </div>
          <div style="display:flex;align-items:center;gap:0.7rem;flex-wrap:wrap;">
            {alert_pill}
            <div class="medlink-session-chip">
              Signed in: {html.escape(facility_name)} ({html.escape(facility_type)})
            </div>
          </div>
        </div>
        """
    )


def render_chart_lead(sentence: str) -> None:
    """Render a short human sentence above a chart instead of a generic title."""
    render_html(f'<div class="med-chart-lead">{html.escape(sentence)}</div>')


def render_empty_state(title: str, subtitle: str) -> None:
    """Render a warm, human empty state."""
    render_html(
        f"""
        <div class="med-empty-state">
          <svg width="36" height="36" viewBox="0 0 36 36" fill="none" style="margin-bottom:0.4rem;">
            <circle cx="18" cy="18" r="16" stroke="#3DAA7D" stroke-width="2.2" fill="#E5F6EE"/>
            <path d="M12 18.5l4 4 8.5-8.5" stroke="#0F5C5C" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
          </svg>
          <div class="med-empty-title">{html.escape(title)}</div>
          <div style="font-size:0.9rem;">{html.escape(subtitle)}</div>
        </div>
        """
    )


def apply_plotly_theme(fig, height: int = 360):
    """Apply MedLink's warm typography and clean gridlines to a Plotly figure."""
    fig.update_layout(
        height=height,
        font=dict(family="DM Sans, sans-serif", color="#1C2B2D", size=12.5),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAF6F0",
        margin=dict(l=24, r=24, t=28, b=28),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(255,255,255,0)",
        ),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor="#0F5C5C",
            font=dict(family="DM Sans, sans-serif", color="#1C2B2D", size=12),
        ),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="#EBE4D8",
        zeroline=False,
        linecolor="#D9D0C3",
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#EBE4D8",
        zeroline=False,
        linecolor="#D9D0C3",
    )
    return fig
