from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from src.app.api import app


def test_mock_model_list_is_available_without_credentials():
    response = TestClient(app).post('/api/models', json={'provider': 'mock'})
    assert response.status_code == 200
    assert response.json()['models'] == ['mock-semantic-v1']


def test_run_list_excludes_ephemeral_app_outputs():
    response = TestClient(app).get('/api/runs')
    assert response.status_code == 200
    assert all(not item['id'].startswith('app/') for item in response.json())
