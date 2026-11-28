import json, os, io, csv, urllib.request, urllib.error
from pathlib import Path
import pandas as pd
import numpy as np
import pytest
from datetime import datetime, timezone

from src.data import fixture_providers, fixture_sync


def _v4_payload():
    return {
        "competition": {"code": "PL"},
        "filters": {"season": "2026"},
        "resultSet": {"count": 2, "first": "2026-08-14", "last": "2027-05-30", "played": 0},
        "matches": [
            {"id": 1, "utcDate": "2026-11-27T20:00:00Z", "status": "TIMED", "matchday": 12,
             "homeTeam": {"name": "Nottingham Forest"}, "awayTeam": {"name": "Chelsea FC"},
             "season": {"startDate": "2026-08-14", "endDate": "2027-05-30"}},
            {"id": 2, "utcDate": "2026-11-28T15:00:00Z", "status": "SCHEDULED", "matchday": 12,
             "homeTeam": {"name": "Liverpool FC"}, "awayTeam": {"name": "Arsenal FC"},
             "season": {"startDate": "2026-08-14", "endDate": "2027-05-30"}},
        ],
    }


class _Resp:
    def __init__(self, payload, headers=None, status=200):
        self._raw = json.dumps(payload).encode('utf-8')
        self.headers = headers or {}
        self.status = status
    def read(self): return self._raw
    def __enter__(self): return self
    def __exit__(self, *a): return False


def test_v4_parse_utc_to_london_and_tbc(tmp_path, monkeypatch):
    payload = _v4_payload()
    payload["matches"][1]["utcDate"] = "2026-11-28"  # date-only => TBC
    payload["resultSet"]["count"] = 2
    monkeypatch.setenv("FOOTBALL_DATA_ORG_TOKEN","test")
    res = fixture_providers.fetch_football_data_org_v4(fetch=False, cutoff=pd.Timestamp("2026-08-01"), raw_dir=tmp_path)
    assert res.status == "missing"
    # parse directly
    rows, rej, skipped, comp = fixture_providers._parse_football_data_org_v4(payload, pd.Timestamp('2026-08-01'))
    assert len(rows) == 2
    r1 = [r for r in rows if r['provider_fixture_id']=='1'][0]
    assert r1['time'] == '20:00'
    assert r1['date'] == pd.Timestamp('2026-11-27')
    r2 = [r for r in rows if r['provider_fixture_id']=='2'][0]
    assert r2['time'] is None  # TBC/unknown - never fabricated


def test_http_429_retry_after(monkeypatch):
    calls = {"n":0}
    import urllib.error as ue
    def fake_urlopen(req, timeout=30):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ue.HTTPError(req.full_url, 429, 'rate', hdrs={'Retry-After':'0'}, fp=io.BytesIO(b'{}'))
        return _Resp({'ok':True}, headers={'X-Requests-Available-Minute':'9'})
    monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)
    payload, meta = fixture_providers._http_get_json('https://api.football-data.org/v4/x', max_retries=2, sleeper=lambda s: None, randomizer=lambda:0)
    assert payload['ok'] is True
    assert calls['n'] == 2
    assert meta['attempts'] == 2


def test_incomplete_result_set_fails_closed(tmp_path, monkeypatch):
    payload = _v4_payload()
    payload['resultSet']['count'] = 99  # mismatch
    cache = tmp_path / 'football_data_org_PL_2026-27.json'
    cache.write_text(json.dumps(payload), encoding='utf-8')
    res = fixture_providers.fetch_football_data_org_v4(fetch=False, cutoff=pd.Timestamp('2026-08-01'), raw_dir=tmp_path)
    assert res.status == 'failed'
    assert 'incomplete' in (res.detail or '')


def test_upcoming_uses_real_time_not_completed_cutoff(tmp_path, monkeypatch):
    store = tmp_path / 'upcoming.csv'
    frame = pd.DataFrame([
        {'fixture_id':'2627:A:B','season_code':'2627','season':'2026/27','matchweek':11,'round':'Matchday 11','date':'2026-11-21','time':'15:00','timezone':'Europe/London','home_team':'A','away_team':'B','status':'scheduled','source':'x','match_id':'2026-11-21_A_B','first_seen_at':'x','updated_at':'x'},
        {'fixture_id':'2627:C:D','season_code':'2627','season':'2026/27','matchweek':12,'round':'Matchday 12','date':'2026-11-28','time':'15:00','timezone':'Europe/London','home_team':'C','away_team':'D','status':'scheduled','source':'x','match_id':'2026-11-28_C_D','first_seen_at':'x','updated_at':'x'},
    ])
    for c in fixture_sync.STORE_COLUMNS:
        if c not in frame.columns: frame[c]=np.nan
    frame.to_csv(store, index=False)
    # matches max completed is 2026-11-25, which would incorrectly hide MW12 under old cutoff logic
    matches = pd.DataFrame({'date':['2026-11-25'],'home_team':['X'],'away_team':['Y']})
    up = fixture_sync.upcoming(matches=matches, store_path=store, now_london=pd.Timestamp('2026-11-27 12:00'))
    assert len(up) == 1
    assert int(pd.to_numeric(up.iloc[0]['matchweek'])) == 12


def test_sync_fails_closed_on_provider_failure(tmp_path, monkeypatch):
    store = tmp_path / 'fixtures' / 'upcoming.csv'
    state = tmp_path / 'fixtures' / 'sync_state.json'
    store.parent.mkdir(parents=True)
    existing = pd.DataFrame([{c: '' for c in fixture_sync.STORE_COLUMNS}])
    existing.loc[0,'fixture_id']='2627:A:B'; existing.loc[0,'season_code']='2627'; existing.loc[0,'season']='2026/27'; existing.loc[0,'matchweek']='12'
    existing.loc[0,'date']='2026-11-28'; existing.loc[0,'time']='15:00'; existing.loc[0,'home_team']='A'; existing.loc[0,'away_team']='B'; existing.loc[0,'status']='scheduled'; existing.loc[0,'source']='x'
    existing.to_csv(store, index=False)
    before = store.read_bytes()
    def fail_fetch(*a, **k):
        return fixture_providers.ProviderResult(provider='football-data-org', role='primary', status='failed', detail='boom')
    monkeypatch.setattr(fixture_providers, 'fetch_football_data_org_v4', fail_fetch)
    monkeypatch.setattr(fixture_sync.fixture_providers, 'fetch_football_data_org_v4', fail_fetch)
    res = fixture_sync.sync_fixtures(fetch=True, matches=pd.DataFrame({'date':['2026-08-01'],'home_team':['X'],'away_team':['Y']}), store_path=store, state_path=state)
    assert res['ok'] is False
    assert store.read_bytes() == before


def test_reschedule_preserves_identity(tmp_path, monkeypatch):
    store = tmp_path / 'upcoming.csv'
    state = tmp_path / 'sync_state.json'
    # initial
    payload1 = _v4_payload()
    cache = tmp_path / 'raw' / 'football_data_org_PL_2026-27.json'
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(payload1), encoding='utf-8')
    res1 = fixture_sync.sync_fixtures(fetch=False, matches=pd.DataFrame({'date':['2026-08-01','2026-08-02'],'home_team':['Chelsea','Arsenal'],'away_team':["Nott'm Forest",'Liverpool']}), store_path=store, state_path=state, raw_dir=tmp_path/'raw')
    assert res1['ok'] is True
    # reschedule match 1
    payload2 = _v4_payload()
    payload2['matches'][0]['utcDate'] = '2026-11-29T16:30:00Z'
    cache.write_text(json.dumps(payload2), encoding='utf-8')
    res2 = fixture_sync.sync_fixtures(fetch=False, matches=pd.DataFrame({'date':['2026-08-01','2026-08-02'],'home_team':['Chelsea','Arsenal'],'away_team':["Nott'm Forest",'Liverpool']}), store_path=store, state_path=state, raw_dir=tmp_path/'raw')
    assert res2['ok'] is True
    out = pd.read_csv(store)
    nf = out[out['home_team']=='Nott\'m Forest'] if 'Nott\'m Forest' in out['home_team'].values else out[out['home_team'].str.contains('Forest', na=False)]
    assert len(nf) == 1
    assert str(nf.iloc[0]['time']) == '16:30'

