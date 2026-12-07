"""Custom styling and HTML building blocks for the interface.

Colours that must work in both light and dark mode are derived from the
current text colour (``currentColor``), so nothing here depends on the theme.
Animations are pure CSS and are switched off for people who prefer reduced motion.
Icons use the Material Symbols font that Streamlit already ships.
"""

from __future__ import annotations

from html import escape

STYLE = """
<style>
:root{
  --dl-teal:#14b8a6; --dl-blue:#4f8cff; --dl-violet:#7c5cff; --dl-pink:#f0629a; --dl-amber:#f5a524;
  --dl-green:#22c55e; --dl-red:#ef5350;
  --dl-gradient:linear-gradient(120deg,#14b8a6 0%,#4f8cff 48%,#7c5cff 100%);
  --dl-ease:cubic-bezier(.2,.8,.2,1);
  --dl-line:color-mix(in srgb,currentColor 12%,transparent);
  --dl-surface:color-mix(in srgb,currentColor 4%,transparent);
}

/* Page atmosphere: soft colour glows over the theme background. */
.stApp{
  background-image:
    radial-gradient(900px 520px at 90% -10%,rgba(124,92,255,.22),transparent 62%),
    radial-gradient(780px 480px at 4% -4%,rgba(20,184,166,.18),transparent 60%),
    radial-gradient(700px 520px at 60% 110%,rgba(240,98,154,.10),transparent 60%);
  background-attachment:fixed;
}
.stSidebar{background-image:linear-gradient(180deg,rgba(20,184,166,.12),rgba(124,92,255,.05) 45%,transparent 75%)}

@keyframes dl-rise{from{opacity:0;transform:translateY(18px)}to{opacity:1;transform:none}}
@keyframes dl-pop{from{opacity:0;transform:scale(.92)}to{opacity:1;transform:none}}
@keyframes dl-spin-in{from{opacity:0;transform:rotate(-120deg) scale(.85)}to{opacity:1;transform:none}}
@keyframes dl-float{0%,100%{transform:translateY(0)}50%{transform:translateY(-8px)}}
@keyframes dl-grow{from{transform:scaleX(0)}}
@keyframes dl-grow-up{from{transform:scaleY(0)}}
@keyframes dl-sheen{to{background-position:200% center}}
@keyframes dl-pulse{0%,100%{opacity:.55}50%{opacity:1}}

.dl-ms{font-family:"Material Symbols Rounded";font-weight:400;font-style:normal;font-size:22px;line-height:1;
  letter-spacing:normal;text-transform:none;white-space:nowrap;direction:ltr;font-feature-settings:"liga";
  -webkit-font-smoothing:antialiased;user-select:none}

/* ---------- sidebar brand ---------- */
.dl-brand{display:flex;align-items:center;gap:.7rem;margin:0 0 .35rem}
.dl-logo{width:40px;height:40px;border-radius:12px;background:var(--dl-gradient);display:grid;place-items:center;
  color:#fff;box-shadow:0 6px 18px rgba(79,140,255,.35)}
.dl-brand-name{font-family:"Space Grotesk",inherit;font-weight:700;font-size:1.3rem;letter-spacing:-.01em;line-height:1.1}
.dl-brand-tag{font-size:.8rem;opacity:.65}

/* ---------- score ring (hero preview and overview) ---------- */
.dl-ring{position:relative;flex:none;width:var(--size,132px);aspect-ratio:1}
.dl-ring-arc{position:absolute;inset:0;border-radius:50%;animation:dl-spin-in 1.1s var(--dl-ease) .2s both;
  -webkit-mask:radial-gradient(farthest-side,transparent calc(100% - var(--thick,12px)),#000 calc(100% - var(--thick,12px) + 1px));
  mask:radial-gradient(farthest-side,transparent calc(100% - var(--thick,12px)),#000 calc(100% - var(--thick,12px) + 1px))}
.dl-ring-value{position:absolute;inset:0;display:grid;place-content:center;text-align:center;
  font-family:"Space Grotesk",inherit;font-weight:700;line-height:1;animation:dl-pop .7s var(--dl-ease) .5s both}
.dl-ring-value b{font-size:calc(var(--size,132px)*.3);font-weight:700}
.dl-ring-value small{font-family:inherit;font-size:.78rem;font-weight:500;opacity:.6;margin-top:.3rem}

/* ---------- landing hero ---------- */
.dl-hero{padding:1.2rem 0 .2rem}
.dl-hero>*{animation:dl-rise .7s var(--dl-ease) both}
.dl-hero>*:nth-child(2){animation-delay:.08s}
.dl-hero>*:nth-child(3){animation-delay:.16s}
.dl-eyebrow{display:inline-flex;align-items:center;gap:.5rem;padding:.3rem .8rem;border-radius:999px;font-size:.8rem;
  font-weight:600;letter-spacing:.02em;border:1px solid color-mix(in srgb,var(--dl-teal) 45%,transparent);
  background:color-mix(in srgb,var(--dl-teal) 12%,transparent)}
.dl-dot{width:7px;height:7px;border-radius:50%;background:var(--dl-teal);animation:dl-pulse 1.8s ease-in-out infinite}
.dl-headline{font-family:"Space Grotesk",inherit;font-weight:700;font-size:clamp(2.3rem,4.3vw,3.7rem);line-height:1.06;
  letter-spacing:-.025em;margin:1.1rem 0 1rem}
.dl-gradient-text{background:linear-gradient(120deg,#14b8a6,#4f8cff,#7c5cff,#14b8a6);background-size:200% auto;
  -webkit-background-clip:text;background-clip:text;color:transparent;animation:dl-sheen 7s linear infinite}
.dl-lead{font-size:1.14rem;line-height:1.65;opacity:.78;max-width:33rem;margin:0}
.dl-note{font-size:.86rem;opacity:.6;margin:.2rem 0 0}

.dl-preview{position:relative;padding:1rem 0;animation:dl-pop .8s var(--dl-ease) .15s both}
.dl-preview::before{content:"";position:absolute;inset:8% 6%;background:var(--dl-gradient);filter:blur(64px);opacity:.28;
  border-radius:40px}
.dl-panel{position:relative;border-radius:22px;padding:1.5rem;animation:dl-float 7s ease-in-out infinite;
  border:1px solid color-mix(in srgb,currentColor 14%,transparent);
  background:color-mix(in srgb,currentColor 5%,transparent);backdrop-filter:blur(14px);
  box-shadow:0 24px 60px rgba(8,12,30,.28)}
.dl-panel-head{display:flex;justify-content:space-between;font-size:.8rem;opacity:.65;margin-bottom:.9rem}
.dl-ring-row{display:flex;align-items:center;gap:1.4rem}
.dl-bars{flex:1;display:grid;gap:.55rem;font-size:.78rem}
.dl-bar-label{display:flex;justify-content:space-between;opacity:.75;margin-bottom:.2rem}
.dl-bar{height:6px;border-radius:3px;background:var(--dl-line);overflow:hidden}
.dl-bar span{display:block;height:100%;border-radius:3px;background:var(--dl-gradient);transform-origin:left;
  animation:dl-grow 1.2s var(--dl-ease) .5s both}
.dl-chips{display:grid;gap:.5rem;margin-top:1.1rem}
.dl-chip{display:flex;align-items:center;gap:.6rem;padding:.55rem .75rem;border-radius:12px;font-size:.84rem;
  background:color-mix(in srgb,currentColor 6%,transparent);animation:dl-rise .6s var(--dl-ease) both}
.dl-chip:nth-child(1){animation-delay:.9s}.dl-chip:nth-child(2){animation-delay:1.05s}.dl-chip:nth-child(3){animation-delay:1.2s}
.dl-chip i{width:8px;height:8px;border-radius:50%;flex:none}
.dl-chip b{margin-left:auto;font-weight:600;font-size:.74rem;padding:.12rem .55rem;border-radius:999px;color:#fff;
  background:var(--dl-gradient)}

.dl-features{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:1rem;margin:2.2rem 0 .6rem}
.dl-feature{position:relative;padding:1.25rem 1.2rem 1.3rem;border-radius:18px;overflow:hidden;
  border:1px solid var(--dl-line);background:var(--dl-surface);
  transition:transform .35s var(--dl-ease),box-shadow .35s var(--dl-ease),border-color .35s;
  animation:dl-rise .7s var(--dl-ease) both}
.dl-feature:nth-child(1){animation-delay:.25s}.dl-feature:nth-child(2){animation-delay:.33s}
.dl-feature:nth-child(3){animation-delay:.41s}.dl-feature:nth-child(4){animation-delay:.49s}
.dl-feature:hover{transform:translateY(-6px);border-color:color-mix(in srgb,var(--accent) 60%,transparent);
  box-shadow:0 18px 40px color-mix(in srgb,var(--accent) 22%,transparent)}
.dl-icon{width:42px;height:42px;border-radius:12px;display:grid;place-items:center;color:var(--accent);
  background:color-mix(in srgb,var(--accent) 16%,transparent)}
.dl-feature .dl-icon{margin-bottom:.9rem}
.dl-feature h3{font-family:"Space Grotesk",inherit;font-size:1.05rem;font-weight:600;margin:0 0 .35rem;padding:0}
.dl-feature p{font-size:.9rem;line-height:1.55;opacity:.7;margin:0}

/* ---------- report: score card ---------- */
.dl-card{border-radius:18px;border:1px solid var(--dl-line);background:var(--dl-surface);padding:1.3rem 1.4rem;
  transition:transform .3s var(--dl-ease),box-shadow .3s var(--dl-ease),border-color .3s;
  animation:dl-rise .6s var(--dl-ease) both}
.dl-card:hover{transform:translateY(-3px);box-shadow:0 14px 34px rgba(8,12,30,.22);
  border-color:color-mix(in srgb,var(--accent,var(--dl-blue)) 55%,transparent)}
.dl-score{display:flex;flex-direction:column;align-items:center;justify-content:space-between;gap:1rem;min-height:390px;text-align:center;
  background-image:linear-gradient(160deg,color-mix(in srgb,var(--dl-teal) 12%,transparent),transparent 45%,
  color-mix(in srgb,var(--dl-violet) 12%,transparent))}
.dl-card-title{align-self:flex-start;font-size:.82rem;font-weight:600;letter-spacing:.06em;text-transform:uppercase;opacity:.62}
.dl-grade{display:inline-flex;align-items:center;gap:.45rem;padding:.3rem .85rem;border-radius:999px;font-weight:600;
  font-size:.92rem;color:var(--tone);background:color-mix(in srgb,var(--tone) 15%,transparent);
  border:1px solid color-mix(in srgb,var(--tone) 40%,transparent)}
.dl-score p{margin:0;font-size:.9rem;opacity:.68}

/* ---------- report: dimension and stat tiles ---------- */
.dl-grid{display:grid;gap:.9rem}
.dl-grid.two{grid-template-columns:repeat(auto-fit,minmax(230px,1fr))}
.dl-grid.stats{grid-template-columns:repeat(auto-fit,minmax(150px,1fr))}
.dl-grid.columns{grid-template-columns:repeat(auto-fill,minmax(270px,1fr))}
.dl-grid>.dl-card:nth-child(2){animation-delay:.06s}.dl-grid>.dl-card:nth-child(3){animation-delay:.12s}
.dl-grid>.dl-card:nth-child(4){animation-delay:.18s}.dl-grid>.dl-card:nth-child(5){animation-delay:.24s}
.dl-grid>.dl-card:nth-child(n+6){animation-delay:.3s}
.dl-dim-head{display:flex;align-items:center;gap:.65rem;font-weight:600}
.dl-dim-head .dl-icon{width:34px;height:34px;border-radius:10px}
.dl-dim-head .dl-ms{font-size:19px}
.dl-dim-value{font-family:"Space Grotesk",inherit;font-size:2rem;font-weight:700;line-height:1.1;margin:.7rem 0 .55rem}
.dl-dim-value small{font-family:inherit;font-size:.82rem;font-weight:500;opacity:.6;margin-left:.45rem}
.dl-meter{height:7px;border-radius:4px;background:var(--dl-line);overflow:hidden}
.dl-meter span{display:block;height:100%;border-radius:4px;transform-origin:left;animation:dl-grow 1.1s var(--dl-ease) .3s both;
  background:linear-gradient(90deg,color-mix(in srgb,var(--accent) 65%,transparent),var(--accent))}
.dl-dim p{margin:.6rem 0 0;font-size:.82rem;opacity:.6;line-height:1.45}
.dl-stat{padding:1rem 1.05rem}
.dl-stat .dl-icon{width:34px;height:34px;border-radius:10px;margin-bottom:.7rem}
.dl-stat .dl-ms{font-size:19px}
.dl-stat-label{font-size:.82rem;opacity:.68}
.dl-stat-value{font-family:"Space Grotesk",inherit;font-size:1.7rem;font-weight:700;line-height:1.15}
.dl-stat-hint{font-size:.76rem;opacity:.55;margin-top:.15rem}
.dl-section{font-family:"Space Grotesk",inherit;font-size:1.5rem;font-weight:600;margin:1.4rem 0 .9rem;padding:0}
.dl-caption{font-size:.85rem;opacity:.6;margin:.7rem 0 0}

/* ---------- report: column cards ---------- */
.dl-col-head{display:flex;flex-wrap:wrap;align-items:center;gap:.4rem;margin-bottom:.8rem}
.dl-col-name{font-weight:600;font-size:1rem;margin-right:.2rem;overflow-wrap:anywhere}
.dl-tag{font-size:.72rem;font-weight:600;padding:.12rem .55rem;border-radius:999px;color:var(--tone);
  background:color-mix(in srgb,var(--tone) 15%,transparent);white-space:nowrap}
.dl-col-meta{display:flex;justify-content:space-between;font-size:.8rem;opacity:.7;margin-bottom:.3rem}
.dl-spark{display:flex;align-items:flex-end;gap:3px;height:54px;margin-top:1rem}
.dl-spark i{flex:1;min-width:2px;border-radius:3px 3px 0 0;transform-origin:bottom;animation:dl-grow-up .8s var(--dl-ease) .35s both;
  background:linear-gradient(180deg,var(--accent),color-mix(in srgb,var(--accent) 35%,transparent))}
.dl-spark-note{font-size:.74rem;opacity:.5;margin-top:.35rem}

/* ---------- report: step list ---------- */
.dl-steps{list-style:none;margin:.2rem 0 0!important;padding:0!important;display:grid;gap:.5rem}
.dl-steps li{margin:0!important;display:flex;gap:.65rem;align-items:flex-start;padding:.6rem .8rem;border-radius:12px;font-size:.92rem;
  line-height:1.45;background:var(--dl-surface);border:1px solid var(--dl-line);animation:dl-rise .5s var(--dl-ease) both}
.dl-steps .dl-ms{font-size:18px;color:var(--dl-teal);margin-top:.08rem}

/* ---------- explore: pill navigation, panels, ranked rows ---------- */
.st-key-explore_view [role="tablist"]{gap:.5rem;padding:.2rem 0 .5rem}
.st-key-explore_view [role="tab"]{padding:.42rem 1rem;border-radius:999px;border:1px solid var(--dl-line);
  background:var(--dl-surface);transition:background .25s,border-color .25s,transform .2s var(--dl-ease)}
.st-key-explore_view [role="tab"] p{font-size:.9rem;font-weight:600}
.st-key-explore_view [role="tab"]:hover{opacity:1;transform:translateY(-1px);border-color:color-mix(in srgb,var(--dl-blue) 55%,transparent)}
.st-key-explore_view [role="tab"][aria-selected="true"]{background:var(--dl-gradient);border-color:transparent;
  box-shadow:0 6px 18px rgba(79,140,255,.3)}
.st-key-explore_view [role="tab"][aria-selected="true"] *{color:#fff!important}
.st-key-explore_view [role="tab"]>div:not([data-testid]){display:none}
.st-key-explore_view [role="tablist"]{border-bottom:0!important;box-shadow:none!important}

[class*="st-key-panel_"]{background-color:var(--dl-surface);animation:dl-rise .55s var(--dl-ease) both;
  background-image:linear-gradient(165deg,color-mix(in srgb,var(--dl-blue) 6%,transparent),transparent 50%)}
.dl-intro{display:flex;align-items:center;gap:.9rem;margin:.4rem 0 .2rem;animation:dl-rise .5s var(--dl-ease) both}
.dl-intro h3{font-family:"Space Grotesk",inherit;font-size:1.3rem;font-weight:600;margin:0;padding:0}
.dl-intro p{margin:.15rem 0 0;font-size:.9rem;line-height:1.5;opacity:.68;max-width:60rem}
.dl-panel-title{font-weight:600;font-size:1rem;margin:0 0 .15rem}
.dl-panel-note{font-size:.82rem;opacity:.6;margin:0 0 .6rem}
.dl-rows{display:grid;gap:.95rem;margin-top:.5rem}
.dl-row{animation:dl-rise .5s var(--dl-ease) both}
.dl-row:nth-child(2){animation-delay:.05s}.dl-row:nth-child(3){animation-delay:.1s}.dl-row:nth-child(4){animation-delay:.15s}
.dl-row:nth-child(n+5){animation-delay:.2s}
.dl-row-top{display:flex;justify-content:space-between;align-items:baseline;gap:.8rem;margin-bottom:.35rem}
.dl-row-top span{font-weight:600;font-size:.92rem;overflow-wrap:anywhere}
.dl-row-top b{font-family:"Space Grotesk",inherit;font-size:1.05rem;font-weight:700;color:var(--accent);white-space:nowrap}
.dl-row small{display:block;margin-top:.35rem;font-size:.78rem;line-height:1.45;opacity:.6}
/* ---------- native elements ---------- */
.st-key-view [role="tablist"]{gap:1.6rem}
.st-key-view [role="tab"]{padding-top:.55rem;padding-bottom:.55rem;transition:opacity .25s}
.st-key-view [role="tab"] p{font-size:1rem;font-weight:600}
.st-key-view [role="tab"]:hover{opacity:.8}

[class*="st-key-cta_"] button:not(:disabled){background:var(--dl-gradient);border:0;color:#fff;font-weight:600;
  box-shadow:0 8px 22px rgba(79,140,255,.32);transition:transform .2s var(--dl-ease),box-shadow .2s var(--dl-ease)}
[class*="st-key-cta_"] button:not(:disabled):hover{transform:translateY(-2px) scale(1.02);color:#fff;
  box-shadow:0 12px 28px rgba(124,92,255,.42)}
[class*="st-key-cta_"] button:not(:disabled):active{transform:scale(.97)}

[class*="st-key-card_"]{transition:transform .3s var(--dl-ease),box-shadow .3s var(--dl-ease);
  background-image:linear-gradient(160deg,color-mix(in srgb,var(--dl-teal) 7%,transparent),transparent 55%);
  animation:dl-rise .55s var(--dl-ease) both}
[class*="st-key-card_"]:hover{transform:translateY(-3px);box-shadow:0 14px 34px rgba(8,12,30,.22)}
[class*="st-key-card_issue_high"]{border-left:3px solid var(--dl-red)}
[class*="st-key-card_issue_medium"]{border-left:3px solid var(--dl-amber)}
[class*="st-key-card_issue_low"]{border-left:3px solid var(--dl-blue)}
.st-key-report_head h1{background:var(--dl-gradient);-webkit-background-clip:text;background-clip:text;color:transparent;
  width:fit-content}
.stMetric{transition:transform .3s var(--dl-ease)}
.stMetric:hover{transform:translateY(-2px)}

@media (prefers-reduced-motion:reduce){
  .dl-hero>*,.dl-preview,.dl-panel,.dl-chip,.dl-feature,.dl-dot,.dl-gradient-text,.dl-ring-arc,.dl-ring-value,.dl-bar span,
  .dl-card,.dl-meter span,.dl-spark i,.dl-steps li,.dl-intro,.dl-row,[class*="st-key-card_"],[class*="st-key-panel_"]{animation:none!important}
  .dl-feature,.dl-card,[class*="st-key-card_"],[class*="st-key-cta_"] button,.stMetric{transition:none!important}
}
</style>
"""

GRADE_TONES = {"A": "#22c55e", "B": "#22c55e", "C": "#f5a524", "D": "#f08a4b", "E": "#ef5350"}
GRADE_ICONS = {"A": "verified", "B": "check_circle", "C": "info", "D": "warning", "E": "error"}
DIMENSION_STYLE = {
    "completeness": ("#14b8a6", "task_alt"),
    "uniqueness": ("#4f8cff", "fingerprint"),
    "consistency": ("#7c5cff", "rule"),
    "validity": ("#f0629a", "verified_user"),
}
TYPE_TONES = {"Integer": "#14b8a6", "Decimal": "#14b8a6", "Text": "#7c5cff", "Boolean": "#f5a524", "Date/Time": "#4f8cff"}


def icon(name: str) -> str:
    return f'<span class="dl-ms" aria-hidden="true">{name}</span>'


def ring(score: int, size: int = 132, thick: int = 12, caption: str = "") -> str:
    """Circular score: a gradient arc covering ``score`` percent of the ring."""
    arc = (
        f"conic-gradient(#14b8a6 0%,#4f8cff {score * 0.55:.1f}%,#7c5cff {score}%,"
        f"color-mix(in srgb,currentColor 12%,transparent) {score}% 100%)"
    )
    small = f"<small>{escape(caption)}</small>" if caption else ""
    return (
        f'<div class="dl-ring" style="--size:{size}px;--thick:{thick}px;width:{size}px">'
        f'<div class="dl-ring-arc" style="background:{arc}"></div>'
        f'<div class="dl-ring-value"><b>{score}</b>{small}</div></div>'
    )


SIDEBAR_BRAND = f"""
<div class="dl-brand">
  <div class="dl-logo">{icon("query_stats")}</div>
  <div><div class="dl-brand-name">DataLens</div><div class="dl-brand-tag">CSV health checker</div></div>
</div>
"""

HERO_TEXT = """
<div class="dl-hero">
  <span class="dl-eyebrow"><span class="dl-dot"></span>Data quality, checked in seconds</span>
  <h1 class="dl-headline">Know if your data is <span class="dl-gradient-text">ready to use.</span></h1>
  <p class="dl-lead">DataLens scores your CSV file, ranks every problem it finds and fixes the ones you choose.
  No code required.</p>
</div>
"""

HERO_NOTE = '<p class="dl-note">Your original file is never modified. Every fix is your choice.</p>'


def _preview_bar(label: str, value: int) -> str:
    return (
        f'<div><div class="dl-bar-label"><span>{label}</span><span>{value}%</span></div>'
        f'<div class="dl-bar"><span style="width:{value}%"></span></div></div>'
    )


HERO_PREVIEW = f"""
<div class="dl-preview" role="img" aria-label="Example report: health score 86 out of 100 with three issues listed">
  <div class="dl-panel" aria-hidden="true">
    <div class="dl-panel-head"><span>Example report</span><span>1,000 records</span></div>
    <div class="dl-ring-row">
      {ring(86, size=124, thick=11, caption="of 100")}
      <div class="dl-bars">
        {_preview_bar("Completeness", 95)}{_preview_bar("Uniqueness", 99)}
        {_preview_bar("Consistency", 96)}{_preview_bar("Validity", 96)}
      </div>
    </div>
    <div class="dl-chips">
      <div class="dl-chip"><i style="background:#f5a524"></i>12 duplicate records<b>Fix</b></div>
      <div class="dl-chip"><i style="background:#f0629a"></i>Numbers stored as text<b>Fix</b></div>
      <div class="dl-chip"><i style="background:#4f8cff"></i>14 missing salaries<b>Fix</b></div>
    </div>
  </div>
</div>
"""

_FEATURES = [
    ("speed", "#14b8a6", "Health score", "One score out of 100, broken down by what is holding it back."),
    ("fact_check", "#4f8cff", "Ranked issues", "Every problem in one list, most serious first, each with a fix."),
    ("radar", "#7c5cff", "Anomaly detection", "Machine learning flags unusual records and explains why."),
    ("download", "#f0629a", "Clean export", "Download the cleaned file, a reusable script and a report."),
]

FEATURES = (
    '<div class="dl-features">'
    + "".join(
        f'<div class="dl-feature" style="--accent:{colour}"><div class="dl-icon">{icon(name)}</div>'
        f"<h3>{title}</h3><p>{text}</p></div>"
        for name, colour, title, text in _FEATURES
    )
    + "</div>"
)


# ---------------------------------------------------------------- report building blocks

def section(title: str) -> str:
    return f'<h2 class="dl-section">{escape(title)}</h2>'


def score_card(score: int, grade: str, label: str, clean_rows: int, rows: int) -> str:
    tone = GRADE_TONES[grade]
    return (
        f'<div class="dl-card dl-score" role="group" aria-label="Health score {score} out of 100, grade {grade}, {label}">'
        '<div class="dl-card-title">Health score</div>'
        f'{ring(score, size=190, thick=16, caption="out of 100")}'
        f'<span class="dl-grade" style="--tone:{tone}">{icon(GRADE_ICONS[grade])}Grade {grade} · {escape(label)}</span>'
        f"<p>{clean_rows:,} of {rows:,} records have no detected issue.</p></div>"
    )


def dimension_cards(dimensions: dict[str, float], affected: dict[str, int], descriptions: dict[str, str]) -> str:
    cards = []
    for name, value in dimensions.items():
        colour, symbol = DIMENSION_STYLE[name]
        count = affected[name]
        cards.append(
            f'<div class="dl-card dl-dim" style="--accent:{colour}">'
            f'<div class="dl-dim-head"><div class="dl-icon">{icon(symbol)}</div>{name.capitalize()}</div>'
            f'<div class="dl-dim-value">{value:.1f}%<small>{count:,} record{"" if count == 1 else "s"} affected</small></div>'
            f'<div class="dl-meter"><span style="width:{value:.1f}%"></span></div>'
            f"<p>{escape(descriptions[name])}</p></div>"
        )
    return f'<div class="dl-grid two">{"".join(cards)}</div>'


def stat_tiles(tiles: list[tuple[str, str, str, str, str]]) -> str:
    """Tiles of (icon, colour, label, value, hint)."""
    return '<div class="dl-grid stats">' + "".join(
        f'<div class="dl-card dl-stat" style="--accent:{colour}"><div class="dl-icon">{icon(symbol)}</div>'
        f'<div class="dl-stat-label">{escape(label)}</div><div class="dl-stat-value">{escape(value)}</div>'
        f'<div class="dl-stat-hint">{escape(hint)}</div></div>'
        for symbol, colour, label, value, hint in tiles
    ) + "</div>"


def column_cards(columns: list[dict]) -> str:
    """Cards built from dicts with: name, type, issues, complete (0-1), unique, bars (counts), numeric."""
    cards = []
    for column in columns:
        tone = TYPE_TONES.get(column["type"], "#8b95a7")
        found = column["issues"]
        status = (
            f'<span class="dl-tag" style="--tone:#f5a524">{found} issue{"" if found == 1 else "s"}</span>' if found
            else '<span class="dl-tag" style="--tone:#22c55e">No issues</span>'
        )
        peak = max(column["bars"], default=0)
        bars = "".join(
            f'<i style="height:{max(4, round(100 * count / peak))}%"></i>' for count in column["bars"]
        ) if peak else ""
        note = "Distribution of values" if column["numeric"] else "Most common values"
        spark = f'<div class="dl-spark" aria-hidden="true">{bars}</div><div class="dl-spark-note">{note}</div>' if bars else ""
        cards.append(
            f'<div class="dl-card" style="--accent:{tone}">'
            f'<div class="dl-col-head"><span class="dl-col-name">{escape(str(column["name"]))}</span>'
            f'<span class="dl-tag" style="--tone:{tone}">{escape(column["type"])}</span>{status}</div>'
            f'<div class="dl-col-meta"><span>{column["complete"]:.1%} complete</span>'
            f'<span>{column["unique"]:,} unique</span></div>'
            f'<div class="dl-meter"><span style="width:{100 * column["complete"]:.1f}%"></span></div>{spark}</div>'
        )
    return f'<div class="dl-grid columns">{"".join(cards)}</div>'


def step_list(lines: list[str]) -> str:
    return '<ul class="dl-steps">' + "".join(
        f"<li>{icon('check_circle')}<span>{escape(line)}</span></li>" for line in lines
    ) + "</ul>"

# ---------------------------------------------------------------- explore building blocks

def intro(symbol: str, colour: str, title: str, text: str) -> str:
    """Heading for an Explore sub-page: icon, title and a one-line explanation."""
    return (
        f'<div class="dl-intro"><div class="dl-icon" style="--accent:{colour}">{icon(symbol)}</div>'
        f"<div><h3>{escape(title)}</h3><p>{escape(text)}</p></div></div>"
    )


def panel_title(title: str, note: str = "") -> str:
    extra = f'<p class="dl-panel-note">{escape(note)}</p>' if note else ""
    return f'<p class="dl-panel-title">{escape(title)}</p>{extra}'


def ranked_rows(rows: list[tuple[str, str, float, str, str]]) -> str:
    """Rows of (label, value, bar fraction 0-1, note, colour), each with a proportional bar."""
    return '<div class="dl-rows">' + "".join(
        f'<div class="dl-row" style="--accent:{colour}"><div class="dl-row-top"><span>{escape(str(label))}</span>'
        f"<b>{escape(value)}</b></div>"
        f'<div class="dl-meter"><span style="width:{100 * min(max(fraction, 0), 1):.1f}%"></span></div>'
        + (f"<small>{escape(note)}</small>" if note else "")
        + "</div>"
        for label, value, fraction, note, colour in rows
    ) + "</div>"
