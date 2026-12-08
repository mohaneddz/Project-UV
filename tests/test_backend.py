import importlib.util
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope='module')
def client():
    pytest.importorskip('flask')
    pytest.importorskip('flask_cors')
    spec = importlib.util.spec_from_file_location('backend_app', os.path.join(ROOT, 'web', 'backend', 'app.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.app.test_client()


def test_forecast_is_labelled_climatology_and_deterministic(client):
    first = client.get('/api/forecast?country=Algeria').get_json()
    second = client.get('/api/forecast?country=Algeria').get_json()
    assert first['method'] == 'climatology'
    assert first['disclaimer']
    assert first['forecast'] == second['forecast']
    assert len(first['forecast']) == 7


def test_unknown_country_is_404(client):
    assert client.get('/api/forecast?country=Atlantis').status_code == 404


def test_prediction_is_labelled_heuristic(client):
    body = client.post('/api/predict/uv', json={'country': 'Algeria', 'cloud_cover': 0}).get_json()
    assert body['method'] == 'heuristic'
    assert 0 <= body['prediction'] <= 12


def test_more_cloud_means_lower_uv(client):
    clear = client.post('/api/predict/uv', json={'cloud_cover': 0}).get_json()['prediction']
    cloudy = client.post('/api/predict/uv', json={'cloud_cover': 100}).get_json()['prediction']
    assert cloudy <= clear


def test_bad_input_is_400_not_500(client):
    assert client.post('/api/predict/uv', json={'ozone': 'abc'}).status_code == 400
    assert client.post('/api/predict/uv').status_code == 400
