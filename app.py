import gradio as gr
import pandas as pd
import sys
import os
import json
import html
import math
import logging
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

# Add backend to path so we can import from it
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

from model import create_complete_prediction, NoGameError

STAT_MAP = {"Points": "Points", "Assists": "Assists", "Rebounds": "Rebounds"}

# Load player names for autocomplete
_players_csv = os.path.join(os.path.dirname(__file__), 'backend', 'data', 'cached_all_players.csv')
_players_df = pd.read_csv(_players_csv)
ALL_PLAYER_NAMES = sorted(_players_df['full_name'].dropna().tolist())

_autocomplete_head = f"""
<script>
(function() {{
    const names = {json.dumps(ALL_PLAYER_NAMES)};
    // Accent-insensitive: "jokic" finds "Nikola Jokić".
    const fold = function(s) {{ return s.normalize('NFD').replace(/[\\u0300-\\u036f]/g, '').toLowerCase().trim(); }};
    const folded = names.map(fold);

    const dropdown = document.createElement('div');
    dropdown.className = 'ld-ac';
    dropdown.style.display = 'none';

    function showSuggestions(inp) {{
        if (!dropdown.parentNode) document.body.appendChild(dropdown);
        const q = fold(inp.value);
        if (!q) {{ dropdown.style.display = 'none'; return; }}
        const matches = [];
        for (var i = 0; i < names.length && matches.length < 8; i++) if (folded[i].includes(q)) matches.push(names[i]);
        if (!matches.length) {{ dropdown.style.display = 'none'; return; }}
        dropdown.innerHTML = '';
        matches.forEach(function(name) {{
            const item = document.createElement('div');
            item.className = 'ld-ac-item';
            item.textContent = name;
            item.onmousedown = function(e) {{
                e.preventDefault();
                inp.value = name;
                inp.dispatchEvent(new Event('input', {{bubbles: true}}));
                dropdown.style.display = 'none';
            }};
            dropdown.appendChild(item);
        }});
        const r = inp.getBoundingClientRect();
        dropdown.style.top = (r.bottom + 4) + 'px';
        dropdown.style.left = r.left + 'px';
        dropdown.style.width = r.width + 'px';
        dropdown.style.display = 'block';
    }}

    function tryAttach() {{
        var inp = document.querySelector('#player-input input, #player-input textarea');
        if (!inp || inp._acAttached) return false;
        inp._acAttached = true;
        inp.addEventListener('input', function() {{ showSuggestions(inp); }});
        inp.addEventListener('focus', function() {{ if (inp.value) showSuggestions(inp); }});
        inp.addEventListener('blur', function() {{ setTimeout(function() {{ dropdown.style.display = 'none'; }}, 150); }});
        inp.addEventListener('keydown', function(e) {{ if (e.key === 'Escape' || e.key === 'Enter') dropdown.style.display = 'none'; }});
        observer.disconnect();
        return true;
    }}

    var observer = new MutationObserver(tryAttach);
    function start() {{ if (!tryAttach()) observer.observe(document.body, {{ childList: true, subtree: true }}); }}
    if (document.body) start(); else document.addEventListener('DOMContentLoaded', start);
}})();
</script>
"""

custom_css = """
:root {
    --ld-bg: #09090b; --ld-card: #18181b; --ld-raised: #27272a; --ld-line: #3f3f46; --ld-soft: #27272a;
    --ld-muted: #a1a1aa; --ld-faint: #71717a; --ld-text: #fafafa;
    --ld-accent: #16a34a; --ld-accent-hover: #15803d; --ld-accent-text: #4ade80; --ld-danger: #fca5a5;
}
.gradio-container { background: var(--ld-bg) !important; width: 100% !important; max-width: 1040px !important; margin: auto !important; font-variant-numeric: tabular-nums; }
body, gradio-app { background: var(--ld-bg) !important; }
footer { display: none !important; }

.ld-top { display: flex; justify-content: space-between; align-items: baseline; padding: 8px 0 14px; border-bottom: 1px solid var(--ld-soft); }
.ld-brand { font-weight: 700; font-size: 14px; color: var(--ld-text); letter-spacing: -0.01em; }
.ld-brand span { color: var(--ld-faint); font-weight: 500; }
.ld-date { color: var(--ld-faint); font-size: 13px; white-space: nowrap; }

/* Command bar: strip Gradio's block chrome so it reads as one row */
#ld-bar { gap: 8px !important; align-items: stretch; background: none !important; border: 0 !important; padding: 0 !important; margin: 16px 0 !important; }
#ld-bar > div, #ld-bar .block { background: none !important; border: 0 !important; padding: 0 !important; box-shadow: none !important; }
#player-input textarea, #stat-input input, #stat-input .wrap {
    height: 40px !important; background: var(--ld-card) !important; border: 1px solid var(--ld-soft) !important;
    border-radius: 8px !important; color: var(--ld-text) !important; font-size: 14px !important; box-shadow: none !important;
}
#player-input textarea { padding: 10px 12px !important; resize: none !important; line-height: 18px !important; min-height: 40px !important; overflow-y: hidden !important; }
#player-input textarea:focus { border-color: var(--ld-line) !important; background: var(--ld-raised) !important; }
#stat-input { min-width: 128px !important; max-width: 140px !important; }
#run-btn {
    height: 40px !important; min-width: 88px !important; max-width: 100px !important; border: 0 !important; border-radius: 8px !important;
    background: var(--ld-accent) !important; color: #fff !important; font-weight: 600 !important; font-size: 14px !important;
    transition: transform 160ms cubic-bezier(0.23, 1, 0.32, 1), background-color 150ms ease-out !important;
}
@media (hover: hover) and (pointer: fine) { #run-btn:hover { background: var(--ld-accent-hover) !important; } }
#run-btn:active { transform: scale(0.97); }

.ld-ac { position: fixed; z-index: 99999; padding: 4px; background: var(--ld-raised); border: 1px solid var(--ld-line); border-radius: 8px; max-height: 280px; overflow-y: auto; box-shadow: 0 8px 24px rgba(0,0,0,0.5); }
.ld-ac-item { padding: 8px 10px; border-radius: 6px; color: var(--ld-text); font-size: 14px; cursor: pointer; }
@media (hover: hover) and (pointer: fine) { .ld-ac-item:hover { background: var(--ld-line); } }

#ld-out, #ld-out > div { background: none !important; border: 0 !important; padding: 0 !important; }
.ld-status { font-size: 13px; color: var(--ld-muted); display: flex; gap: 8px; align-items: center; }
.ld-status .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--ld-accent-text); animation: ld-blink 1s ease-in-out infinite; }
@keyframes ld-blink { 50% { opacity: 0.3; } }
.ld-err { font-size: 13px; color: var(--ld-danger); overflow-wrap: anywhere; }
.ld-empty { color: var(--ld-faint); font-size: 14px; padding: 48px 16px; text-align: center; border: 1px dashed var(--ld-soft); border-radius: 12px; }
.ld-empty strong { color: var(--ld-muted); font-weight: 500; }

@keyframes ld-enter { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
.ld-grid { display: grid; grid-template-columns: 280px 1fr; gap: 12px; animation: ld-enter 220ms cubic-bezier(0.23, 1, 0.32, 1) both; }
.ld-panel { background: var(--ld-card); border: 1px solid var(--ld-soft); border-radius: 12px; padding: 16px; color: var(--ld-text); }
.ld-label { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; color: var(--ld-faint); margin: 0 0 10px; }
.ld-name { font-size: 15px; font-weight: 600; }
.ld-match { font-size: 13px; color: var(--ld-muted); margin-top: 2px; }
.ld-num { font-size: 48px; font-weight: 700; letter-spacing: -0.03em; line-height: 1; margin: 20px 0 6px; }
.ld-num small { font-size: 14px; font-weight: 500; color: var(--ld-muted); letter-spacing: 0; margin-left: 6px; }
.ld-kv { display: flex; justify-content: space-between; font-size: 13px; padding: 6px 0; border-top: 1px solid var(--ld-soft); }
.ld-kv span:first-child { color: var(--ld-muted); }
.ld-kv .up { color: var(--ld-accent-text); }
.ld-kv .down { color: var(--ld-danger); }
.ld-strip { position: relative; height: 44px; margin: 4px 8px 20px; }
.ld-strip::before { content: ""; position: absolute; left: 0; right: 0; top: 22px; height: 1px; background: var(--ld-line); }
.ld-strip i { position: absolute; top: 18px; width: 9px; height: 9px; margin-left: -4.5px; border-radius: 50%; background: var(--ld-muted); }
.ld-strip b { position: absolute; top: 8px; width: 2px; height: 29px; margin-left: -1px; background: var(--ld-accent-text); }
.ld-strip em { position: absolute; top: 40px; font-style: normal; font-size: 11px; color: var(--ld-faint); transform: translateX(-50%); }
.ld-table { width: 100%; border-collapse: collapse; font-size: 13px; border: 0 !important; margin: 0 !important; }
#ld-out .ld-table tr { border: 0 !important; }
#ld-out .ld-table th, #ld-out .ld-table td { border-left: 0 !important; border-right: 0 !important; border-top: 0 !important; padding-left: 0 !important; padding-right: 0 !important; }
.ld-table th { text-align: left; font-weight: 500; color: var(--ld-faint); padding: 6px 0; border: 0; border-bottom: 1px solid var(--ld-soft); background: none; }
.ld-table td { padding: 7px 0; border: 0; border-bottom: 1px solid var(--ld-soft); background: none; color: var(--ld-text); }
.ld-table td:not(:first-child), .ld-table th:not(:first-child) { text-align: right; white-space: nowrap; }
.ld-short { display: none; }
.ld-table tr:last-child td { border-bottom: 0; }
.ld-feats { display: grid; grid-template-columns: repeat(6, 1fr); gap: 1px; background: var(--ld-soft); border-radius: 8px; overflow: hidden; }
.ld-feats div { background: var(--ld-card); padding: 10px 12px; }
.ld-feats span { display: block; font-size: 11px; color: var(--ld-faint); }
.ld-feats strong { font-size: 15px; font-weight: 600; white-space: nowrap; }
.ld-full { grid-column: 1 / -1; }
.ld-disclaimer { text-align: center; color: var(--ld-faint); font-size: 12px; padding: 24px 0; }

@media (max-width: 760px) {
    .ld-grid { grid-template-columns: 1fr; }
    .ld-feats { grid-template-columns: repeat(3, 1fr); }
    .ld-long { display: none; }
    .ld-short { display: inline; }
    #ld-bar { flex-wrap: wrap; }
    #ld-bar > #player-input { flex-basis: 100% !important; }
    #stat-input, #run-btn { max-width: none !important; }
}
@media (max-width: 400px) {
    .ld-brand span { display: none; }
    .ld-feats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (prefers-reduced-motion: reduce) {
    .ld-grid { animation: none; }
    .ld-status .dot { animation-duration: 2.4s; }
    #run-btn:active { transform: none; }
}
"""

MODEL_LABELS = {
    'linear': 'Linear', 'bayesian': 'Bayesian Ridge', 'random_forest': 'Random Forest',
    'gradient_boost': 'Gradient Boost', 'xgboost': 'XGBoost', 'lightgbm': 'LightGBM',
}
STAT_SHORT = {'Points': 'PTS', 'Rebounds': 'REB', 'Assists': 'AST'}
L5_KEY = {'Points': 'pts_5g_avg', 'Rebounds': 'reb_5g_avg', 'Assists': 'ast_5g_avg'}

EMPTY_HTML = '<div class="ld-empty">No projection yet. Type a player with a game today, e.g. <strong>Nikola Jokić</strong>, and press Enter.</div>'
LOADING_HTML = '<div class="ld-status"><span class="dot"></span>Loading recent games, opponent defense and training 6 models…</div>'


def error_html(message):
    return f'<div class="ld-err">{html.escape(message)}</div>'


def _num(v):
    """float(v), or None when missing, non-numeric or NaN."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _signed(v):
    if round(v, 1) == 0:
        return "0.0"
    return f"{'+' if v > 0 else '−'}{abs(v):.1f}"


def render_ledger(result, target_stat):
    """Render a create_complete_prediction result as the Ledger results grid."""
    pred = float(result['prediction'])
    ctx = result.get('game_context', {})
    f = result.get('features', {})
    models = sorted(result.get('individual_predictions', {}).items(), key=lambda kv: kv[1], reverse=True)
    vals = [v for _, v in models] or [pred]
    lo, hi = min(vals), max(vals)
    pad = max((hi - lo) * 0.25, 0.5)
    a, b = lo - pad, hi + pad
    pos = lambda v: (v - a) / (b - a) * 100
    l5 = _num(f.get(L5_KEY.get(target_stat, '')))
    home = bool(ctx.get('is_home'))
    raw_opp = str(ctx.get('opponent') or 'UNK')
    opp = None if raw_opp.upper() in ('UNK', 'N/A') else html.escape(raw_opp)
    def g(k, source=f):
        v = _num(source.get(k))
        return '—' if v is None else f"{v:.1f}"
    feats = [
        ('PTS', g('pts_5g_avg')), ('REB', g('reb_5g_avg')), ('AST', g('ast_5g_avg')), ('MIN', g('mins_5g_avg')),
        ('2PM / 3PM', f"{g('fga_5g_avg')} / {g('fg3a_5g_avg')}"),
        ('USG%', g('usage_rate', result if 'usage_rate' in result else f) if result.get('usage_known', True) else '—'),
        ('FTM', g('fta_5g_avg')), ('Opp PTS allowed', g('opp_pts_allowed')), ('Opp REB allowed', g('opp_reb_allowed')),
        ('Opp AST allowed', g('opp_ast_allowed')), ('Venue', 'Home' if home else 'Away'), ('Opponent', opp or '—'),
    ]
    l5_rows = '' if l5 is None else (
        f'<div class="ld-kv"><span>Last 15 days avg</span><span>{float(l5):.1f}</span></div>'
        f'<div class="ld-kv"><span>vs last 15</span><span class="{"up" if pred >= l5 else "down"}">{_signed(pred - l5)}</span></div>'
    )
    # Confidence is partly model agreement, so with one model it reads a meaningless 99%: show the count instead.
    conf = _num(result.get('confidence'))
    conf_row = f'<div class="ld-kv"><span>Models</span><span>{len(models)} of {len(MODEL_LABELS)}</span></div>'
    if conf is not None:
        conf_row += f'<div class="ld-kv"><span>Confidence</span><span>{round(conf)}%</span></div>' if len(models) >= 2 \
            else '<div class="ld-kv"><span>Confidence</span><span title="Needs at least 2 models">—</span></div>'
    return f"""
<div class="ld-grid">
  <section class="ld-panel">
    <p class="ld-label">Ensemble · {STAT_SHORT.get(target_stat, html.escape(target_stat))}</p>
    <div class="ld-name">{html.escape(str(result['player']))}</div>
    <div class="ld-match">{f"{'vs' if home else '@'} {opp}" if opp else 'Opponent unknown'} · {'Home' if home else 'Away'}</div>
    <div class="ld-num">{pred:.1f}<small>{html.escape(target_stat.lower())}</small></div>
    {l5_rows}
    <div class="ld-kv"><span>Model range</span><span>{lo:.1f} – {hi:.1f}</span></div>
    {conf_row}
  </section>
  <section class="ld-panel">
    <p class="ld-label">Model spread</p>
    <div class="ld-strip" role="img" aria-label="Model predictions from {lo:.1f} to {hi:.1f}, ensemble {pred:.1f}">
      {''.join(f'<i style="left:{pos(v):.1f}%"></i>' for _, v in models)}
      <b style="left:{pos(pred):.1f}%"></b>
      <em style="left:{pos(lo):.1f}%">{lo:.1f}</em><em style="left:{pos(hi):.1f}%">{hi:.1f}</em>
    </div>
    <table class="ld-table">
      <thead><tr><th>Model</th><th>Prediction</th><th><span class="ld-long">vs ensemble</span><span class="ld-short" title="vs ensemble">Δ</span></th></tr></thead>
      <tbody>{''.join(f'<tr><td>{MODEL_LABELS.get(m, html.escape(m))}</td><td>{v:.1f}</td><td>{_signed(v - pred)}</td></tr>' for m, v in models)}</tbody>
    </table>
  </section>
  <section class="ld-panel ld-full">
    <p class="ld-label">Model inputs · last 15 days</p>
    <div class="ld-feats">{''.join(f'<div><span>{k}</span><strong>{v}</strong></div>' for k, v in feats)}</div>
  </section>
</div>"""


METADATA_PATH = os.path.join(os.path.dirname(__file__), 'backend', 'data', 'cache_metadata.json')


def data_freshness_text(path=METADATA_PATH):
    """When data is scraped. No clock time is promised: GitHub starts the 08:00 UTC cron hours late."""
    text = 'Data refreshes about once a day; the exact time varies.'
    try:
        with open(path) as f:
            # The scraper writes a naive timestamp from a UTC GitHub runner.
            updated = datetime.fromisoformat(json.load(f)['last_updated']).replace(tzinfo=timezone.utc)
    except (OSError, ValueError, KeyError, TypeError):
        return text
    return f"{text} Last updated {updated.astimezone(ZoneInfo('America/New_York')).strftime('%b %-d, %-I:%M %p')} ET."


def predict_player_stats(player_name, target_stat):
    """Generator: yields a loading line, then the result (or an error line)."""
    name = (player_name or '').strip()
    if not name:
        yield error_html('Enter a player name.')
        return
    yield LOADING_HTML
    try:
        result = create_complete_prediction(name, STAT_MAP.get(target_stat, target_stat))
    except NoGameError:
        yield error_html(f'{name} has no game today.')
        return
    except Exception:
        logging.exception('Prediction failed for %r (%s)', name, target_stat)
        yield error_html('Something went wrong while running the models. Try again in a minute.')
        return
    if result is None:
        yield error_html(f'Prediction failed for {name}. Player not found or not enough data.')
        return
    yield render_ledger(result, target_stat)


with gr.Blocks(title="NBA Predictive Analytics", css=custom_css, theme=gr.themes.Base(
    primary_hue="green",
    neutral_hue="zinc",
    font=gr.themes.GoogleFont("Inter"),
)) as demo:

    gr.HTML(f"""
    <header class="ld-top">
        <div class="ld-brand">NBA Predictive Analytics <span>· Model desk</span></div>
        <div class="ld-date">{date.today().strftime('%a, %b %-d')}</div>
    </header>
    """)

    with gr.Row(elem_id="ld-bar"):
        player_input = gr.Textbox(
            label="Player Name", show_label=False, placeholder="Player name",
            elem_id="player-input", scale=4, container=False,
        )
        stat_input = gr.Dropdown(
            label="Target Stat", show_label=False, choices=["Points", "Rebounds", "Assists"],
            value="Points", elem_id="stat-input", scale=1, container=False,
        )
        predict_btn = gr.Button("Run", elem_id="run-btn", scale=0)

    output = gr.HTML(EMPTY_HTML, elem_id="ld-out")

    gr.on(
        triggers=[predict_btn.click, player_input.submit],
        fn=predict_player_stats,
        inputs=[player_input, stat_input],
        outputs=output,
        show_progress="hidden",
    )

    # Read once at startup: every scrape commit triggers a redeploy.
    gr.HTML(f'<div class="ld-disclaimer">{data_freshness_text()}<br>'
            'Predictions are for informational purposes only and not guaranteed.</div>')


if __name__ == "__main__":
    demo.launch(head=_autocomplete_head)
