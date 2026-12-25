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
    assert 'Confidence' not in out and 'Last 15' not in out
    assert '0.0' not in out.split('Model inputs')[1]   # missing inputs show a dash, not a fake zero


def test_render_labels_match_the_data_source():
    out = app.render_ledger(make_result(), 'Points')
    assert 'Last 15 days avg' in out and 'last 15 days' in out and 'Last 5' not in out
    assert '2PM / 3PM' in out and 'FTM' in out and 'FGA' not in out


def test_render_nan_and_unknown_usage_show_dash():
    feats = {**make_result()['features'], 'fta_5g_avg': float('nan'), 'pts_5g_avg': None}
    out = app.render_ledger(make_result(features=feats, usage_known=False), 'Points')
    assert 'nan' not in out.lower().replace('nanc', '')
    assert '<span>USG%</span><strong>—</strong>' in out
    assert '<span>FTM</span><strong>—</strong>' in out
    assert 'Last 15 days avg' not in out             # no baseline -> no vs-row


def test_signed_never_shows_negative_zero():
    assert app._signed(-0.04) == '0.0' and app._signed(0.04) == '0.0'
    assert app._signed(-0.06) == '−0.1' and app._signed(1.25) == '+1.2'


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
    with patch('app.create_complete_prediction', side_effect=RuntimeError("HTTPSConnectionPool(host='stats.nba.com')")):
        out = run('X')[-1]
    assert 'ld-err' in out and 'HTTPSConnectionPool' not in out   # no raw exception shown to users


def test_autocomplete_targets_player_input_and_folds_accents():
    assert '#player-input input' in app._autocomplete_head
    assert "normalize('NFD')" in app._autocomplete_head and '\\u0300' in app._autocomplete_head


# --- break-ui fixtures (dev_ledger.py) -------------------------------------

@pytest.mark.parametrize('state', ['demo', 'worst', 'partial', 'error', 'empty', 'loading'])
def test_every_dev_fixture_state_renders(state):
    import dev_ledger
    out = dev_ledger.render_state(state)
    assert isinstance(out, str) and out.strip()
    assert 'Traceback' not in out


def test_unknown_opponent_reads_as_text_not_abbreviation():
    out = app.render_ledger(make_result(game_context={'opponent': 'UNK', 'is_home': 1}), 'Points')
    assert 'Opponent unknown · Home' in out and 'UNK' not in out
    assert '<span>Opponent</span><strong>—</strong>' in out


def test_model_count_always_shown_and_confidence_needs_two_models():
    six = app.render_ledger(make_result(), 'Points')
    assert '<span>6 of 6</span>' in six and '<span>86%</span>' in six
    one = app.render_ledger(make_result(individual_predictions={'xgboost': 7.3}, prediction=7.3, confidence=99.0), 'Points')
    assert '<span>1 of 6</span>' in one and '99%' not in one


# --- data freshness disclaimer -------------------------------------------

@pytest.mark.parametrize('stamp, shown', [
    ('2026-12-15T04:34:28.080401', 'Last updated Dec 14, 11:34 PM ET.'),  # EST, previous day
    ('2027-04-01T16:05:00', 'Last updated Apr 1, 12:05 PM ET.'),          # EDT
])
def test_freshness_shows_last_scrape_in_eastern_time(tmp_path, stamp, shown):
    path = tmp_path / 'meta.json'
    path.write_text(f'{{"last_updated": "{stamp}"}}')
    text = app.data_freshness_text(path)
    assert 'about once a day' in text and text.endswith(shown)


@pytest.mark.parametrize('content', [None, 'not json', '{}', '{"last_updated": null}', '{"last_updated": "soon"}'])
def test_freshness_without_usable_timestamp_keeps_schedule_only(tmp_path, content):
    path = tmp_path / 'meta.json'
    if content is not None:
        path.write_text(content)
    text = app.data_freshness_text(path)
    assert 'about once a day' in text and 'Last updated' not in text


def test_page_footer_includes_freshness_and_predictions_disclaimer():
    footer = [b.value for b in app.demo.blocks.values() if 'ld-disclaimer' in str(getattr(b, 'value', ''))]
    assert len(footer) == 1
    assert app.data_freshness_text() in footer[0] and 'not guaranteed' in footer[0]
