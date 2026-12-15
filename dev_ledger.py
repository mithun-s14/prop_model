"""Dev-only: render the Ledger results grid against demo and worst-case data.

    python dev_ledger.py   ->  http://localhost:7862/?data=worst

Never imported by app.py. Fixtures are shaped exactly like create_complete_prediction's
return value and go through the same render_ledger / predict path the real app uses.
"""
import os
import sys
from unittest.mock import patch

import gradio as gr

sys.path.insert(0, os.path.dirname(__file__))
import app  # noqa: E402

MODELS = ['linear', 'bayesian', 'random_forest', 'gradient_boost', 'xgboost', 'lightgbm']


def result(player, preds, features, opponent='DEN', is_home=1, stat='Points', confidence=84.0, usage=None, usage_known=True):
    preds = dict(zip(MODELS, preds)) if isinstance(preds, list) else preds
    vals = list(preds.values())
    return {
        'player': player,
        'prediction': sum(vals) / len(vals),
        'confidence': confidence,
        'individual_predictions': preds,
        'features': features,
        'game_context': {'opponent': opponent, 'is_home': is_home},
        'target_stat': stat,
        'usage_rate': features.get('usage_rate', 25.0) if usage is None else usage,
        'usage_known': usage_known,
    }


FEATS = {'pts_5g_avg': 32.4, 'reb_5g_avg': 5.2, 'ast_5g_avg': 6.4, 'mins_5g_avg': 34.1, 'fga_5g_avg': 9.8,
         'fg3a_5g_avg': 2.1, 'fta_5g_avg': 9.8, 'stl_5g_avg': 1.9, 'blk_5g_avg': 0.9, 'tov_5g_avg': 2.4,
         'usage_rate': 33.8, 'is_home': 1, 'opp_pts_allowed': 24.1, 'opp_reb_allowed': 5.9,
         'opp_ast_allowed': 6.8, 'opp_fd_allowed': 3.1}

# (stat, result) per state. 'error' / 'empty' / 'loading' render the non-result HTML.
STATES = {
    'demo': ('Points', result('Shai Gilgeous-Alexander', [33.1, 32.6, 34.0, 33.4, 33.8, 32.9], FEATS)),

    # Every realistic failure at once:
    # - player is the raw typed text (create_complete_prediction echoes the input), lowercase + partial
    # - opponent is the 'UNK' fallback from get_tonights_game_context
    # - a linear model extrapolating below zero for a low-assist big; one tree model far out
    # - NaN from last15 `float(x or 0)` (NaN is truthy), usage at the 25.0 silent fallback
    # - numbers past 3 digits on the left (minutes 0 for a DNP-heavy stretch)
    'worst': ('Assists', result(
        'yanic konan niederhäuser (assists tonight?)',
        [-0.4, 0.3, 2.9, 1.1, 1.0, 0.8],
        {**FEATS, 'pts_5g_avg': 3.1, 'reb_5g_avg': 2.4, 'ast_5g_avg': 0.0, 'mins_5g_avg': 0.0,
         'fga_5g_avg': 0.4, 'fg3a_5g_avg': 0.0, 'fta_5g_avg': float('nan'), 'usage_rate': 25.0,
         'opp_pts_allowed': 118.7, 'opp_reb_allowed': 44.9, 'opp_ast_allowed': 29.3},
        opponent='UNK', is_home=0, stat='Assists', confidence=60.0, usage_known=False)),

    # Defensive: features {} (create_complete_prediction returns None before this today); five of six models raised
    'partial': ('Rebounds', result('Kristaps Porziņģis', {'xgboost': 7.3}, {}, confidence=99.0)),

    'error': ('Points', None),
    'empty': ('Points', None),
    'loading': ('Points', None),
}

LONG_ERROR = ("HTTPSConnectionPool(host='stats.nba.com', port=443): Max retries exceeded with url: "
              "/stats/scoreboardv2?DayOffset=0&GameDate=2026-12-15&LeagueID=00 "
              "(Caused by ReadTimeoutError(\"HTTPSConnectionPool(host='stats.nba.com', port=443): Read timed out. (read timeout=30)\"))")


def render_state(name):
    stat, res = STATES.get(name, STATES['demo'])
    if name == 'empty':
        return app.EMPTY_HTML
    if name == 'loading':
        return app.LOADING_HTML
    if name == 'error':
        with patch('app.create_complete_prediction', side_effect=RuntimeError(LONG_ERROR)):
            return list(app.predict_player_stats('Shai Gilgeous-Alexander', stat))[-1]
    with patch('app.create_complete_prediction', return_value=res):
        return list(app.predict_player_stats(res['player'], stat))[-1]


TOGGLE_CSS = """
.dev-toggle { position: fixed; bottom: 20px; left: 50%; transform: translateX(-50%); z-index: 99999; display: flex; gap: 2px;
  padding: 3px; background: #e5e5e5; border-radius: 8px; font: 12px -apple-system, BlinkMacSystemFont, sans-serif; }
.dev-toggle a { padding: 6px 10px; border-radius: 6px; color: #525252; text-decoration: none; }
.dev-toggle a[aria-current] { background: #fff; color: #111; box-shadow: 0 1px 2px rgba(0,0,0,.15); }
"""


def page(request: gr.Request):
    name = request.query_params.get('data', 'demo')
    name = name if name in STATES else 'demo'
    links = ''.join(f'<a href="?data={k}"{" aria-current=\"true\"" if k == name else ""}>{k.title()}</a>' for k in STATES)
    return render_state(name), f'<nav class="dev-toggle">{links}</nav>'


with gr.Blocks(title="Ledger · break-ui", css=app.custom_css + TOGGLE_CSS, theme=gr.themes.Base(
        primary_hue="green", neutral_hue="zinc", font=gr.themes.GoogleFont("Inter"))) as dev:
    gr.HTML('<header class="ld-top"><div class="ld-brand">NBA Predictive Analytics <span>· Model desk</span></div>'
            '<div class="ld-date">Tue, Dec 15</div></header>')
    with gr.Row(elem_id="ld-bar"):
        gr.Textbox(show_label=False, placeholder="Player name", elem_id="player-input", scale=4, container=False)
        gr.Dropdown(show_label=False, choices=["Points", "Rebounds", "Assists"], value="Points",
                    elem_id="stat-input", scale=1, container=False)
        gr.Button("Run", elem_id="run-btn", scale=0)
    out = gr.HTML(elem_id="ld-out")
    gr.HTML('<div class="ld-disclaimer">Predictions are for informational purposes only and not guaranteed.</div>')
    toggle = gr.HTML()
    dev.load(page, outputs=[out, toggle])

if __name__ == '__main__':
    dev.launch(server_port=int(os.environ.get('GRADIO_SERVER_PORT', 7862)))
