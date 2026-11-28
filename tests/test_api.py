from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from src.app.api import app


def test_mock_model_list_is_available_without_credentials():
    response = TestClient(app).post('/api/models', json={'provider': 'mock'})
    assert response.status_code == 200
    assert response.json()['models'] == ['mock-semantic-v1']


def test_upload_stem_keeps_readable_name():
    """上传文件要带原文件名。

    输出目录由音频的 stem 推导（``webapp.process_request``），用 ``csr_<uuid>``
    命名会让运行在历史列表里既认不出课程、又被当成临时目录过滤掉。
    """
    from src.app.api import _upload_stem

    assert _upload_stem("L2 张老师课堂.mp3", "abcdef123456") == "L2_张老师课堂_abcdef12"
    assert _upload_stem(None, "abcdef123456") == "upload_abcdef12"
    assert _upload_stem("a/b:c*.wav", "abcdef123456").startswith("b_c_")


def test_run_list_excludes_ephemeral_app_outputs():
    """临时上传目录不得出现在历史里，命名的工作台结果必须出现。

    早期 Gradio 单页把 outputs/app 整体排除；TypeScript 工作台改为把新上传写进同一
    目录后，整体排除会让刚跑完的任务永远看不到，故改为只排除 app/csr_<uuid>
    （音频指向系统临时文件、关页面即失效）。
    """
    response = TestClient(app).get('/api/runs')
    assert response.status_code == 200
    items = response.json()
    assert all(not item['id'].startswith('app/csr_') for item in items)
    assert all(item['id'] and item['path'] for item in items)
