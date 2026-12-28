"""Look and feel of the dashboard ("Indigo Pop" infographic style): CSS, HTML cards (rings, striped bars, compass,
sparklines, timeline) and chart styling. Pure presentation: no data access in this file."""
from __future__ import annotations

import html
import math

import plotly.graph_objects as go

PINK, CYAN, LAV, MINT, YEL, CORAL = "#FF6FA8", "#5CE1FF", "#A9A2FF", "#8FF0B5", "#FFD76B", "#FF8A7A"
PALETTE = [PINK, CYAN, LAV, MINT, YEL, CORAL, "#7DA2FF", "#F5A3FF"]
BG, CARD, INK, MUTED = "#14143C", "#1E1E52", "#F1F0FF", "#A4A3D6"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="st-"], .stMarkdown, button, input, textarea {{ font-family: 'Poppins', sans-serif !important; }}
.stApp {{
  background:
    radial-gradient(900px 520px at 0% -8%, rgba(255,111,168,.20), transparent 60%),
    radial-gradient(800px 520px at 100% 0%, rgba(92,225,255,.16), transparent 58%),
    radial-gradient(800px 600px at 50% 112%, rgba(169,162,255,.18), transparent 60%),
    {BG};
  color: {INK};
}}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.2rem; max-width: 1280px; }}
h1, h2, h3, h4, h5, p, label, span {{ color: inherit; }}

/* ---------- hero ---------- */
.hero {{ position: relative; overflow: hidden; border-radius: 26px; padding: 30px 36px 32px; margin-bottom: 20px;
  background: linear-gradient(120deg, #2B2A7A 0%, #5B3A9E 50%, #E0579A 100%);
  border: 1px solid rgba(255,255,255,.18); box-shadow: 0 16px 44px rgba(0,0,0,.45); }}
.hero::before {{ content:""; position:absolute; right:-40px; top:-90px; width:300px; height:300px; border-radius:50%;
  background: radial-gradient(circle at 35% 35%, rgba(255,215,107,.95), rgba(255,138,122,.55) 50%, rgba(255,111,168,0) 72%); }}
.hero::after {{ content:""; position:absolute; right:150px; bottom:-70px; width:190px; height:190px; border-radius:50%;
  background: radial-gradient(circle, rgba(92,225,255,.45), rgba(92,225,255,0) 70%); }}
.hero h1 {{ margin:0; padding:0; font-size:2.35rem; font-weight:700; color:#fff; letter-spacing:.2px; position:relative; z-index:1; }}
.hero p {{ margin:8px 0 0; color:#F3E9FF; font-size:1.05rem; position:relative; z-index:1; font-weight:300; }}
.live {{ display:inline-flex; align-items:center; gap:8px; margin-top:16px; padding:6px 16px; border-radius:99px; position:relative; z-index:1;
  background:rgba(20,20,60,.55); color:#fff; font-size:.82rem; border:1px solid rgba(255,255,255,.22); }}
.live i {{ width:8px; height:8px; border-radius:50%; background:{MINT}; box-shadow:0 0 0 0 rgba(143,240,181,.7); animation:pulse 1.8s infinite; }}
@keyframes pulse {{ 70% {{ box-shadow:0 0 0 9px rgba(143,240,181,0);}} 100% {{ box-shadow:0 0 0 0 rgba(143,240,181,0);}} }}

/* ---------- cards ---------- */
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(225px,1fr)); gap:16px; margin:6px 0 20px; }}
.card {{ position:relative; border-radius:22px; padding:18px 20px 16px; background:{CARD};
  border:1px solid rgba(255,255,255,.08); box-shadow:0 10px 28px rgba(5,5,30,.40);
  transition: transform .25s ease, border-color .25s ease; animation: rise .6s ease both; overflow:hidden; }}
.card:hover {{ transform: translateY(-4px); border-color: var(--accent,{PINK}); }}
.card::before {{ content:""; position:absolute; right:-34px; top:-34px; width:110px; height:110px; border-radius:50%;
  background:var(--accent,{PINK}); opacity:.13; }}
@keyframes rise {{ from {{ opacity:0; transform: translateY(14px);}} to {{ opacity:1; transform:none;}} }}
.card .lbl {{ font-size:.74rem; letter-spacing:.14em; text-transform:uppercase; color:{MUTED}; font-weight:600; display:flex; gap:9px; align-items:center; }}
.card .lbl::before {{ content:""; width:9px; height:9px; border-radius:50%; background:var(--accent,{PINK}); display:inline-block; }}
.card .big {{ font-size:2.45rem; font-weight:700; line-height:1.05; margin:8px 0 2px; color:#fff; }}
.card .big small {{ font-size:1rem; font-weight:400; color:{MUTED}; margin-left:5px; }}
.card .sub {{ font-size:.86rem; color:{MUTED}; margin-top:4px; line-height:1.45; }}
.chip {{ display:inline-block; padding:3px 12px; border-radius:99px; font-size:.76rem; font-weight:600; color:{BG}; background:var(--c,{PINK}); white-space:nowrap; }}
.row {{ display:flex; align-items:center; justify-content:space-between; gap:10px; }}
.gauge {{ height:10px; border-radius:99px; margin-top:14px; position:relative;
  background:linear-gradient(90deg,{MINT} 0%,{YEL} 20%,{CORAL} 38%,{PINK} 55%,{LAV} 78%,#7A4DD8 100%); }}
.gauge b {{ position:absolute; top:-5px; width:6px; height:20px; border-radius:4px; background:#fff; box-shadow:0 0 0 2px {BG}; transform:translateX(-3px); }}
.bar {{ height:11px; border-radius:99px; background:rgba(255,255,255,.10); margin-top:14px; overflow:hidden; }}
.bar b {{ display:block; height:100%; border-radius:99px; background:var(--c,{CYAN});
  background-image:repeating-linear-gradient(135deg, rgba(255,255,255,.28) 0 6px, rgba(255,255,255,0) 6px 12px); }}
.spark {{ width:100%; height:36px; margin-top:8px; display:block; }}

/* ---------- panels ---------- */
.panel {{ border-radius:22px; padding:18px 22px; background:{CARD}; border:1px solid rgba(255,255,255,.08); box-shadow:0 10px 28px rgba(5,5,30,.40);
  animation: rise .6s ease both; }}
.panel h4 {{ margin:0 0 12px; font-size:.78rem; letter-spacing:.14em; text-transform:uppercase; color:{MUTED}; font-weight:600; }}
.rings {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; text-align:center; }}
.rings div.rg {{ padding:8px 4px; }}
.rings .rl {{ font-size:.82rem; color:{MUTED}; margin-top:4px; line-height:1.35; }}
.sbar {{ margin:11px 0; }}
.sbar .t {{ display:flex; justify-content:space-between; font-size:.84rem; color:{INK}; margin-bottom:5px; }}
.sbar .t span:last-child {{ color:{MUTED}; }}
.hours {{ display:grid; grid-template-columns:repeat(24,1fr); gap:5px; margin-top:6px; }}
.hours div {{ border-radius:8px; height:34px; display:flex; align-items:flex-end; justify-content:center; font-size:.62rem; color:{BG}; font-weight:600; padding-bottom:3px; }}
.hlab {{ display:grid; grid-template-columns:repeat(24,1fr); gap:5px; margin-top:4px; font-size:.64rem; color:{MUTED}; text-align:center; }}
.tl {{ position:relative; display:flex; justify-content:space-between; gap:10px; padding-top:34px; margin-top:4px; }}
.tl::before {{ content:""; position:absolute; left:2%; right:2%; top:16px; height:3px; border-radius:3px; background:linear-gradient(90deg,{PINK},{LAV},{CYAN}); }}
.tl .ev {{ flex:1; text-align:center; position:relative; }}
.tl .ev i {{ position:absolute; left:50%; top:-26px; transform:translateX(-50%); width:20px; height:20px; border-radius:50% 50% 50% 0; rotate:-45deg; background:var(--c); box-shadow:0 0 0 4px {CARD}; }}
.tl .ev b {{ display:block; color:#fff; font-size:1.05rem; }}
.tl .ev span {{ display:block; color:{MUTED}; font-size:.8rem; line-height:1.35; }}

/* ---------- briefing, alerts, sections ---------- */
.brief {{ border-radius:24px; padding:24px 28px; background:linear-gradient(135deg, rgba(255,111,168,.20), rgba(30,30,82,.95) 55%);
  border:1px solid rgba(255,111,168,.30); border-left:7px solid {PINK}; box-shadow:0 12px 32px rgba(5,5,30,.4); animation: rise .6s ease both; }}
.brief h3 {{ margin:0 0 10px; font-size:1.5rem; font-weight:700; color:#fff; line-height:1.3; }}
.brief p {{ color:#DAD8FF; font-size:1rem; line-height:1.7; margin:0 0 14px; }}
.meta {{ display:flex; gap:8px; flex-wrap:wrap; }}
.meta span {{ font-size:.76rem; color:{MUTED}; padding:4px 12px; border-radius:99px; background:rgba(255,255,255,.07); border:1px solid rgba(255,255,255,.09); }}
.tip {{ border-radius:20px; padding:16px 20px; background:{CARD}; border:1px solid rgba(255,255,255,.08); border-left:6px solid var(--c,{CYAN}); animation: rise .7s ease both; height:100%; }}
.tip .t {{ font-size:.74rem; letter-spacing:.13em; text-transform:uppercase; color:{MUTED}; font-weight:600; }}
.tip .v {{ font-size:1.4rem; font-weight:700; color:#fff; margin:4px 0; }}
.tip .d {{ font-size:.86rem; color:{MUTED}; }}
.sec {{ display:flex; align-items:center; gap:12px; margin:30px 0 10px; font-size:1.2rem; font-weight:700; color:#fff; }}
.sec::before {{ content:""; width:12px; height:12px; border-radius:50%; background:{PINK}; box-shadow:18px 0 0 {CYAN}, 36px 0 0 {LAV}; margin-right:36px; }}
.sec::after {{ content:""; flex:1; height:1px; background:linear-gradient(90deg, rgba(255,255,255,.28), transparent); }}
.alertc {{ border-radius:20px; padding:16px 20px; margin:10px 0; background:{CARD}; border:1px solid rgba(255,255,255,.08); border-left:7px solid var(--c); }}
.alertc .h {{ display:flex; gap:10px; align-items:center; flex-wrap:wrap; font-size:1.02rem; color:#fff; font-weight:600; }}
.alertc .a3 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; margin-top:10px; }}
.alertc .a3 div {{ background:rgba(255,255,255,.05); border-radius:14px; padding:10px 14px; font-size:.88rem; color:#DAD8FF; line-height:1.5; }}
.alertc .a3 b {{ display:block; color:{MUTED}; font-size:.72rem; letter-spacing:.12em; text-transform:uppercase; margin-bottom:3px; }}
.okc {{ border-radius:20px; padding:16px 22px; background:linear-gradient(120deg, rgba(143,240,181,.18), {CARD}); border:1px solid rgba(143,240,181,.35);
  border-left:7px solid {MINT}; color:#fff; font-weight:500; }}

/* ---------- streamlit widgets: same look on every tab ---------- */
[role="tablist"], [data-baseweb="tab-list"] {{ gap:8px; flex-wrap:wrap; border-bottom:none !important; }}
[role="tablist"] [role="tab"] {{ border-radius:99px !important; padding:9px 22px !important; background:rgba(255,255,255,.06) !important;
  border:1px solid rgba(255,255,255,.10) !important; color:#CFCDFF !important; font-weight:500; height:auto; }}
[role="tablist"] [role="tab"][aria-selected="true"] {{ background:linear-gradient(90deg,{PINK},{LAV}) !important; color:#fff !important; border-color:transparent !important; }}
[role="tablist"] [role="tab"] p {{ color:inherit !important; font-size:.98rem; }}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {{ display:none !important; }}
div[data-testid="stMetric"] {{ background:{CARD}; border:1px solid rgba(255,255,255,.08); border-left:5px solid {CYAN}; border-radius:18px; padding:12px 16px; }}
div[data-testid="stMetricValue"] {{ color:#fff; font-weight:700; }}
div[data-testid="stMetricLabel"] p {{ color:{MUTED} !important; text-transform:uppercase; letter-spacing:.1em; font-size:.74rem; }}
div[data-testid="stDataFrame"] {{ border-radius:16px; overflow:hidden; border:1px solid rgba(255,255,255,.08); }}
div[data-testid="stAlert"] {{ border-radius:16px; background:{CARD}; border:1px solid rgba(255,255,255,.10); }}
div[data-baseweb="select"] > div {{ background:{CARD} !important; border-radius:14px !important; border:1px solid rgba(255,255,255,.12) !important; }}
div[data-testid="stRadio"] label {{ color:{INK}; }}
div[data-testid="stPlotlyChart"] {{ background:{CARD}; border-radius:20px; padding:6px 8px; border:1px solid rgba(255,255,255,.07); box-shadow:0 8px 24px rgba(5,5,30,.35); }}
hr {{ border-color:rgba(255,255,255,.10) !important; }}
a {{ color:{CYAN}; }}
.foot {{ text-align:center; color:#7F7EB4; font-size:.8rem; margin:38px 0 6px; line-height:1.7; }}
</style>
"""


def hero(title: str, subtitle: str, updated: str) -> str:
    return (f'<div class="hero"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p>'
            f'<div class="live"><i></i>Updated {html.escape(updated)}</div></div>')


# ------------------------------------------------------------------ categories
def aqi_cat(v: float) -> tuple[str, str]:
    for lim, name, col in [(50, "Good", MINT), (100, "Moderate", YEL), (150, "Unhealthy for sensitive", CORAL),
                           (200, "Unhealthy", PINK), (300, "Very unhealthy", LAV)]:
        if v <= lim:
            return name, col
    return "Hazardous", "#7A4DD8"


def uv_cat(v: float) -> tuple[str, str]:
    for lim, name, col in [(2.9, "Low", MINT), (5.9, "Moderate", YEL), (7.9, "High", CORAL), (10.9, "Very high", PINK)]:
        if v <= lim:
            return name, col
    return "Extreme", LAV


# ------------------------------------------------------------------ small graphics
def spark(values, color: str = CYAN) -> str:
    v = [float(x) for x in values if x == x]
    if len(v) < 2:
        return ""
    lo, hi = min(v), max(v)
    rng = (hi - lo) or 1.0
    pts = [(100 * i / (len(v) - 1), 28 - 24 * (x - lo) / rng) for i, x in enumerate(v)]
    line = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
    gid = f"g{abs(hash(color + line)) % 10**8}"
    return (f'<svg class="spark" viewBox="0 0 100 32" preserveAspectRatio="none"><defs><linearGradient id="{gid}" x1="0" y1="0" x2="0" y2="1">'
            f'<stop offset="0" stop-color="{color}" stop-opacity=".5"/><stop offset="1" stop-color="{color}" stop-opacity="0"/></linearGradient></defs>'
            f'<polygon points="0,32 {line} 100,32" fill="url(#{gid})"/><polyline points="{line}" fill="none" stroke="{color}" '
            'stroke-width="2" vector-effect="non-scaling-stroke" stroke-linejoin="round"/></svg>')


def ring(pct: float, color: str = CYAN, size: int = 92, text: str | None = None) -> str:
    pct = max(0.0, min(100.0, pct))
    c = 2 * math.pi * 34
    txt = text if text is not None else f"{pct:.0f}%"
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 92 92"><circle cx="46" cy="46" r="34" fill="none" stroke="rgba(255,255,255,.14)" stroke-width="11"/>'
            f'<circle cx="46" cy="46" r="34" fill="none" stroke="{color}" stroke-width="11" stroke-linecap="round" stroke-dasharray="{c * pct / 100:.1f} {c:.1f}" '
            f'transform="rotate(-90 46 46)"/><text x="46" y="52" text-anchor="middle" fill="#fff" font-size="17" font-weight="700" '
            f'font-family="Poppins, sans-serif">{html.escape(txt)}</text></svg>')


def rings_panel(title: str, items: list[tuple[float, str, str, str | None]]) -> str:
    """items = (percent, colour, label, centre text)"""
    cells = "".join(f'<div class="rg">{ring(p, c, 104, t)}<div class="rl">{html.escape(lab)}</div></div>' for p, c, lab, t in items)
    return f'<div class="panel"><h4>{html.escape(title)}</h4><div class="rings">{cells}</div></div>'


def stripe_bars(title: str, items: list[tuple[str, float, str, str]]) -> str:
    """items = (label, percent, colour, right-hand text)"""
    rows = "".join(f'<div class="sbar"><div class="t"><span>{html.escape(lab)}</span><span>{html.escape(r)}</span></div>'
                   f'<div class="bar" style="margin-top:0"><b style="width:{max(2, min(100, p)):.0f}%;--c:{c}"></b></div></div>' for lab, p, c, r in items)
    return f'<div class="panel"><h4>{html.escape(title)}</h4>{rows}</div>'


def compass(deg: float) -> str:
    rot = (deg + 180) % 360  # arrow points where the wind blows to
    return ('<svg width="96" height="96" viewBox="0 0 92 92"><circle cx="46" cy="46" r="38" fill="rgba(255,255,255,.05)" stroke="rgba(255,255,255,.20)" stroke-width="2"/>'
            f'<g fill="{MUTED}" font-size="9" font-weight="700" text-anchor="middle" font-family="Poppins, sans-serif">'
            '<text x="46" y="15">N</text><text x="80" y="49">E</text><text x="46" y="84">S</text><text x="12" y="49">W</text></g>'
            f'<g transform="rotate({rot:.0f} 46 46)"><path d="M46 20 L53 50 L46 45 L39 50 Z" fill="{PINK}"/><circle cx="46" cy="46" r="3" fill="#fff"/></g></svg>')


def hour_strip(labels: list[str], values: list[float], colors: list[str], texts: list[str]) -> str:
    cells = "".join(f'<div style="background:{c}" title="{html.escape(l)}: {html.escape(t)}">{html.escape(t)}</div>' for l, c, t in zip(labels, colors, texts))
    labs = "".join(f"<span>{html.escape(l)}</span>" for l in labels)
    return f'<div class="hours">{cells}</div><div class="hlab">{labs}</div>'


def timeline(events: list[tuple[str, str, str, str]]) -> str:
    """events = (time, title, detail, colour)"""
    evs = "".join(f'<div class="ev" style="--c:{c}"><i></i><b>{html.escape(t)}</b><span>{html.escape(title)}<br>{html.escape(d)}</span></div>' for t, title, d, c in events)
    return f'<div class="panel"><h4>Key moments today</h4><div class="tl">{evs}</div></div>'


def card(label: str, big: str, unit: str = "", sub: str = "", extra: str = "", accent: str = PINK, chip: str = "", delay: float = 0.0) -> str:
    head = f'<div class="row"><div class="big">{big}<small>{unit}</small></div>{chip}</div>'
    return (f'<div class="card" style="--accent:{accent};animation-delay:{delay:.2f}s"><div class="lbl">{html.escape(label)}</div>'
            f'{head}<div class="sub">{sub}</div>{extra}</div>')


def card_with_visual(label: str, visual: str, big: str, unit: str, sub: str, accent: str, delay: float = 0.0) -> str:
    return (f'<div class="card" style="--accent:{accent};animation-delay:{delay:.2f}s"><div class="lbl">{html.escape(label)}</div>'
            f'<div class="row" style="margin-top:8px"><div><div class="big">{big}<small>{unit}</small></div><div class="sub">{sub}</div></div>{visual}</div></div>')


def chip(text: str, color: str) -> str:
    return f'<span class="chip" style="--c:{color}">{html.escape(text)}</span>'


def section(title: str) -> str:
    return f'<div class="sec">{html.escape(title)}</div>'


def alert_card(level_name: str, label: str, metric: str, peak, source: str, texts: list[tuple[str, str]], color: str) -> str:
    body = "".join(f"<div><b>{html.escape(t)}</b>{html.escape(x or 'Not affected')}</div>" for t, x in texts)
    return (f'<div class="alertc" style="--c:{color}"><div class="h">{chip(level_name, color)} {html.escape(label)} '
            f'<span style="color:{MUTED};font-weight:400;font-size:.85rem">{html.escape(metric)} · peak {html.escape(str(peak))} · text by {html.escape(source)}</span></div>'
            f'<div class="a3">{body}</div></div>')


def ok_card(text: str) -> str:
    return f'<div class="okc">{html.escape(text)}</div>'


# ------------------------------------------------------------------ charts
def _rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def base_layout(fig: go.Figure, title: str, height: int = 280) -> go.Figure:
    fig.update_layout(title=dict(text=title, x=0.02, font=dict(size=15, color=INK)), height=height, margin=dict(l=12, r=12, t=48, b=10),
                      hovermode="x unified", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=INK, family="Poppins, sans-serif"),
                      legend=dict(orientation="h", y=1.14, x=1, xanchor="right", bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(showgrid=False, tickformat="%H:%M", nticks=7, zeroline=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,.09)", zeroline=False)
    return fig


def area(x, series: list[tuple[str, object, str]], title: str, bands=None, yrange=None, height: int = 280) -> go.Figure:
    """Smooth overlapping areas (like the infographic). series = (name, y, colour)."""
    fig = go.Figure()
    for name, y, col in series:
        fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines", line=dict(color=col, width=3, shape="spline", smoothing=.8),
                                 fill="tozeroy", fillcolor=_rgba(col, 0.22), hovertemplate="%{y:.1f}<extra>" + name + "</extra>"))
    if bands:
        for lo, hi, col in bands:
            if yrange and lo >= yrange[1]:
                continue
            fig.add_hrect(y0=lo, y1=min(hi, yrange[1]) if yrange else hi, fillcolor=col, opacity=.10, line_width=0, layer="below")
    base_layout(fig, title, height)
    if yrange:
        fig.update_yaxes(range=list(yrange))
    fig.update_layout(showlegend=len(series) > 1)
    return fig


def bars(x, y, colors, title: str, fmt: str = ".0f", height: int = 280, yrange=None) -> go.Figure:
    fig = go.Figure(go.Bar(x=x, y=y, marker=dict(color=colors, cornerradius=6), hovertemplate="%{y:" + fmt + "}<extra></extra>"))
    base_layout(fig, title, height)
    fig.update_layout(showlegend=False, bargap=.22)
    if yrange:
        fig.update_yaxes(range=list(yrange))
    return fig


def radar(categories: list[str], series: list[tuple[str, list[float], str]], title: str, height: int = 330) -> go.Figure:
    fig = go.Figure()
    for name, vals, col in series:
        fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=categories + categories[:1], name=name, fill="toself",
                                      fillcolor=_rgba(col, 0.30), line=dict(color=col, width=2.5), hovertemplate="%{theta}: %{r:.0f}<extra>" + name + "</extra>"))
    fig.update_layout(title=dict(text=title, x=0.02, font=dict(size=15, color=INK)), height=height, margin=dict(l=78, r=78, t=60, b=34),
                      paper_bgcolor="rgba(0,0,0,0)", font=dict(color=INK, family="Poppins, sans-serif"),
                      legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"),
                      polar=dict(bgcolor="rgba(255,255,255,.04)", radialaxis=dict(range=[0, 100], showticklabels=False, gridcolor="rgba(255,255,255,.15)"),
                                 angularaxis=dict(gridcolor="rgba(255,255,255,.15)", tickfont=dict(size=11))))
    return fig
