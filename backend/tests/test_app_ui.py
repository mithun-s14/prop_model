"""Ledger frontend (app.py): result rendering and the predict generator's response structure."""
import os
import sys
from unittest.mock import patch

import pytest

pytest.importorskip('gradio')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import app  # noqa: E402
from model import NoGameError  # noqa: E402

PREDS = {'linear': 28.5, 'bayesian': 26.2, 'random_forest': 30.0,
         'gradient_boost': 29.0, 'xgboost': 29.2, 'lightgbm': 27.6}


def make_result(**over):
    r = {
        'player': 'Nikola Jokić',
        'prediction': sum(PREDS.values()) / len(PREDS),
        'confidence': 86.4,
        'individual_predictions': dict(PREDS),
        'features': {'pts_5g_avg': 28.6, 'reb_5g_avg': 12.8, 'ast_5g_avg': 10.2, 'mins_5g_avg': 36.0,
                     'fga_5g_avg': 19.4, 'fg3a_5g_avg': 4.2, 'fta_5g_avg': 7.0, 'usage_rate': 30.1, 'is_home': 0,
                     'opp_pts_allowed': 22.3, 'opp_reb_allowed': 11.6, 'opp_ast_allowed': 4.1},
        'game_context': {'opponent': 'OKC', 'is_home': 0},
        'target_stat': 'Points',
        'usage_rate': 30.1,
    }
    r.update(over)
    return r


def run(name, stat='Points'):
    return list(app.predict_player_stats(name, stat))


# --- rendering -----------------------------------------------------------

def test_render_shows_ensemble_matchup_and_every_model():
    out = app.render_ledger(make_result(), 'Points')
    assert '28.4' in out                      # ensemble, 1 decimal
    assert '@ OKC · Away' in out
    assert 'Ensemble · PTS' in out
    for label in app.MODEL_LABELS.values():
        assert label in out
    assert out.count('<i style="left:') == 6   # one dot per model on the spread strip
    assert '26.2 – 30.0' in out                # model range


def test_render_vs_last5_sign_and_class():
    up = app.render_ledger(make_result(prediction=30.0), 'Points')
    down = app.render_ledger(make_result(prediction=27.0), 'Points')
    assert 'class="up">+1.4' in up
    assert 'class="down">−1.6' in down


def test_render_uses_stat_specific_last5():
    out = app.render_ledger(make_result(prediction=11.8, target_stat='Rebounds'), 'Rebounds')
    assert 'Ensemble · REB' in out and '<span>12.8</span>' in out


def test_render_strip_positions_stay_in_bounds():
    out = app.render_ledger(make_result(), 'Points')
    import re
    lefts = [float(x) for x in re.findall(r'left:([-\d.]+)%', out)]
    assert lefts and all(0 <= x <= 100 for x in lefts)


def test_render_identical_models_no_div_by_zero():
    same = {k: 20.0 for k in PREDS}
    out = app.render_ledger(make_result(prediction=20.0, individual_predictions=same), 'Points')
    assert '20.0 – 20.0' in out


def test_render_escapes_html_and_tolerates_missing_fields():
    r = make_result(player='<script>x</script>', confidence=None, features={})
    out = app.render_ledger(r, 'Points')
    assert '<script>' not in out and '&lt;script&gt;' in out
    assert 'Confidence' not in out and 'Last 5 avg' not in out


# --- predict generator -----------------------------------------------------

def test_empty_name_errors_without_calling_model():
    with patch('app.create_complete_prediction') as m:
        assert run('   ') == [app.error_html('Enter a player name.')]
    m.assert_not_called()


def test_success_yields_loading_then_result():
    with patch('app.create_complete_prediction', return_value=make_result()) as m:
        out = run('  Nikola Jokić ', 'Points')
    m.assert_called_once_with('Nikola Jokić', 'Points')
    assert out[0] == app.LOADING_HTML
    assert 'ld-grid' in out[-1] and len(out) == 2


def test_no_game_message():
    with patch('app.create_complete_prediction', side_effect=NoGameError('x')):
        assert 'LeBron James has no game today.' in run('LeBron James')[-1]


def test_none_result_and_exception_are_errors_and_escaped():
    with patch('app.create_complete_prediction', return_value=None):
        assert 'ld-err' in run('<b>Nobody</b>')[-1]
        assert '<b>' not in run('<b>Nobody</b>')[-1]
    with patch('app.create_complete_prediction', side_effect=RuntimeError('boom')):
        assert 'Error: boom' in run('X')[-1]


def test_autocomplete_targets_player_input_and_folds_accents():
    assert '#player-input input' in app._autocomplete_head
    assert "normalize('NFD')" in app._autocomplete_head and '\\u0300' in app._autocomplete_head
