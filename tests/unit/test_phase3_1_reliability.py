import json, io, urllib.error, urllib.request
import pandas as pd
import numpy as np
from src.data import fixture_providers, fixture_sync


def _payload(matches=None, count=None):
    matches = matches or [{
        "id": 1, "utcDate": "2026-03-29T01:30:00Z", "status": "TIMED", "matchday": 30,
        "homeTeam": {"name": "Arsenal FC"}, "awayTeam": {"name": "Chelsea FC"},
        "season": {"startDate": "2026-08-14", "endDate": "2027-05-30"}
    }]
    return {"competition":{"code":"PL"},"filters":{"season":"2026"},
            "resultSet":{"count": count if count is not None else len(matches), "first":"2026-08-14","last":"2027-05-30","played":0},
            "matches": matches}


class _Resp:
    def __init__(self, payload, headers=None, status=200):
        self._raw = json.dumps(payload).encode('utf-8')
        self.headers = headers or {}
        self.status = status
    def read(self): return self._raw
    def __enter__(self): return self
    def __exit__(self, *a): return False


def test_utc_to_london_gmt():
    # Winter GMT: UTC == London
    rows, _, _, _ = fixture_providers._parse_football_data_org_v4(_payload([{
        "id":1,"utcDate":"2026-11-27T20:00:00Z","status":"TIMED","matchday":12,
        "homeTeam":{"name":"Arsenal FC"},"awayTeam":{"name":"Chelsea FC"},
        "season":{"startDate":"2026-08-14","endDate":"2027-05-30"}}]), pd.Timestamp('2026-08-01'))
    assert rows[0]['time'] == '20:00'
    assert str(rows[0]['date'].date()) == '2026-11-27'


def test_utc_to_london_bst():
    # Summer BST: London is UTC+1
    rows, _, _, _ = fixture_providers._parse_football_data_org_v4(_payload([{
        "id":1,"utcDate":"2026-08-15T14:00:00Z","status":"TIMED","matchday":1,
        "homeTeam":{"name":"Arsenal FC"},"awayTeam":{"name":"Chelsea FC"},
        "season":{"startDate":"2026-08-14","endDate":"2027-05-30"}}]), pd.Timestamp('2026-08-01'))
    assert rows[0]['time'] == '15:00'  # 14:00 UTC -> 15:00 BST


def test_dst_spring_transition():
    # UK spring forward 2027-03-28 01:00 UTC -> 02:00 BST; 01:30 UTC becomes 02:30 BST
    rows, _, _, _ = fixture_providers._parse_football_data_org_v4(_payload([{
        "id":1,"utcDate":"2027-03-28T01:30:00Z","status":"TIMED","matchday":30,
        "homeTeam":{"name":"Arsenal FC"},"awayTeam":{"name":"Chelsea FC"},
        "season":{"startDate":"2026-08-14","endDate":"2027-05-30"}}]), pd.Timestamp('2026-08-01'))
    assert rows[0]['time'] == '02:30'


def test_dst_autumn_transition():
    # UK autumn fallback 2026-10-25 01:00 UTC -> 01:00 GMT (clocks back). 00:30 UTC is 01:30 BST before? Use clear case: 01:30 UTC on 2026-10-25 is 01:30 GMT.
    rows, _, _, _ = fixture_providers._parse_football_data_org_v4(_payload([{
        "id":1,"utcDate":"2026-10-25T01:30:00Z","status":"TIMED","matchday":9,
        "homeTeam":{"name":"Arsenal FC"},"awayTeam":{"name":"Chelsea FC"},
        "season":{"startDate":"2026-08-14","endDate":"2027-05-30"}}]), pd.Timestamp('2026-08-01'))
    assert rows[0]['time'] == '01:30'


def test_unknown_kickoff_tbc_no_fabricated_1500():
    rows, _, _, _ = fixture_providers._parse_football_data_org_v4(_payload([{
        "id":1,"utcDate":"2026-11-28","status":"SCHEDULED","matchday":12,
        "homeTeam":{"name":"Arsenal FC"},"awayTeam":{"name":"Chelsea FC"},
        "season":{"startDate":"2026-08-14","endDate":"2027-05-30"}}]), pd.Timestamp('2026-08-01'))
    assert rows[0]['time'] is None
    assert rows[0]['date'] == pd.Timestamp('2026-11-28')


def test_duplicate_provider_ids_rejected():
    matches = [{
        "id":1,"utcDate":"2026-11-28T15:00:00Z","status":"TIMED","matchday":12,
        "homeTeam":{"name":"Arsenal FC"},"awayTeam":{"name":"Chelsea FC"},
        "season":{"startDate":"2026-08-14","endDate":"2027-05-30"}
    }, {
        "id":1,"utcDate":"2026-11-28T16:00:00Z","status":"TIMED","matchday":12,
        "homeTeam":{"name":"Liverpool FC"},"awayTeam":{"name":"Everton FC"},
        "season":{"startDate":"2026-08-14","endDate":"2027-05-30"}
    }]
    rows, rejected, _, comp = fixture_providers._parse_football_data_org_v4(_payload(matches), pd.Timestamp('2026-08-01'))
    assert len(rows) == 1
    assert any('duplicate provider match id' in str(r.get('reason','')) for r in rejected)


def test_incomplete_response_cannot_replace_schedule(tmp_path, monkeypatch):
    store = tmp_path/'upcoming.csv'; state = tmp_path/'sync_state.json'; store.parent.mkdir(parents=True, exist_ok=True)
    # seed store
    pd.DataFrame([{"fixture_id":"2627:Arsenal:Chelsea","season_code":"2627","season":"2026/27","matchweek":12,"round":"Matchday 12","date":"2026-11-28","time":"15:00","timezone":"Europe/London","home_team":"Arsenal","away_team":"Chelsea","status":"scheduled","source":"x","match_id":"2026-11-28_Arsenal_Chelsea"}]).to_csv(store,index=False)
    before = store.read_bytes()
    # incomplete payload (resultSet mismatch)
    payload = _payload(count=99)
    cache = tmp_path/'raw'/'football_data_org_PL_2026-27.json'; cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(payload), encoding='utf-8')
    res = fixture_sync.sync_fixtures(fetch=False, matches=pd.DataFrame({'date':['2026-08-01','2026-08-02'],'home_team':['Chelsea','Arsenal'],'away_team':['Liverpool',"Nott'm Forest"]}), store_path=store, state_path=state, raw_dir=tmp_path/'raw')
    assert res['ok'] is False
    assert store.read_bytes() == before


def test_provider_error_fails_safe_no_store_overwrite(tmp_path, monkeypatch):
    store = tmp_path/'upcoming.csv'; state = tmp_path/'sync_state.json'; store.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"fixture_id":"2627:Arsenal:Chelsea","season_code":"2627","season":"2026/27","matchweek":12,"round":"Matchday 12","date":"2026-11-28","time":"15:00","timezone":"Europe/London","home_team":"Arsenal","away_team":"Chelsea","status":"scheduled","source":"x","match_id":"2026-11-28_Arsenal_Chelsea"}]).to_csv(store,index=False)
    before = store.read_bytes()
    def bad(*a, **k):
        return fixture_providers.ProviderResult(provider='football-data-org', role='primary', status='failed', detail='HTTP 500')
    monkeypatch.setattr(fixture_sync.fixture_providers, 'fetch_football_data_org_v4', bad)
    res = fixture_sync.sync_fixtures(fetch=True, matches=pd.DataFrame({'date':['2026-08-01','2026-08-02'],'home_team':['Chelsea','Arsenal'],'away_team':['Liverpool',"Nott'm Forest"]}), store_path=store, state_path=state)
    assert res['ok'] is False
    assert store.read_bytes() == before


def test_http_429_fails_safe_and_respects_retry_limit(monkeypatch):
    calls={"n":0}
    def fake_urlopen(req, timeout=30):
        calls["n"] += 1
        raise urllib.error.HTTPError(req.full_url, 429, 'rate', hdrs={'Retry-After':'0'}, fp=io.BytesIO(b'{}'))
    monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)
    try:
        fixture_providers._http_get_json('https://api.football-data.org/v4/x', max_retries=2, sleeper=lambda s: None, randomizer=lambda:0)
        assert False, "should have raised"
    except Exception as e:
        assert '429' in str(e) or 'Rate' in type(e).__name__
    assert calls['n'] == 3  # initial + 2 retries


def test_secrets_not_exposed_in_redaction():
    msg = fixture_providers._redact_secret("X-Auth-Token: abcdef1234567890TOKEN")
    assert 'abcdef1234567890TOKEN' not in msg
    assert '[REDACTED]' in msg


def test_reschedule_preserves_identity_and_cancelled_safe(tmp_path):
    raw = tmp_path/'raw'; raw.mkdir()
    p1 = _payload([{
        "id":1,"utcDate":"2026-11-28T15:00:00Z","status":"TIMED","matchday":12,
        "homeTeam":{"name":"Arsenal FC"},"awayTeam":{"name":"Chelsea FC"},
        "season":{"startDate":"2026-08-14","endDate":"2027-05-30"}}])
    (raw/'football_data_org_PL_2026-27.json').write_text(json.dumps(p1), encoding='utf-8')
    store=tmp_path/'upcoming.csv'; state=tmp_path/'sync_state.json'
    matches=pd.DataFrame({'date':['2026-08-01','2026-08-02'],'home_team':['Chelsea','Arsenal'],'away_team':['Liverpool',"Nott'm Forest"]})
    r1=fixture_sync.sync_fixtures(fetch=False,matches=matches,store_path=store,state_path=state,raw_dir=raw,now_london=pd.Timestamp('2026-11-20 12:00'))
    assert r1['ok']
    p2 = _payload([{
        "id":1,"utcDate":"2026-11-29T16:00:00Z","status":"POSTPONED","matchday":12,
        "homeTeam":{"name":"Arsenal FC"},"awayTeam":{"name":"Chelsea FC"},
        "season":{"startDate":"2026-08-14","endDate":"2027-05-30"}}])
    (raw/'football_data_org_PL_2026-27.json').write_text(json.dumps(p2), encoding='utf-8')
    r2=fixture_sync.sync_fixtures(fetch=False,matches=matches,store_path=store,state_path=state,raw_dir=raw,now_london=pd.Timestamp('2026-11-20 12:00'))
    assert r2['ok']
    df=pd.read_csv(store)
    assert len(df)==1
    assert df.iloc[0]['status'] in ('postponed','scheduled','rescheduled')
