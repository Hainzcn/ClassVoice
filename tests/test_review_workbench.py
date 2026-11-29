"""复核、迁移、导出与问答的实际行为契约，不依赖 GPU 或云模型。"""
import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.app.review import save_review, revision, resolve_audio, interaction_pairs
from src.app import api as server
from fastapi.testclient import TestClient


@pytest.fixture
def run(tmp_path, monkeypatch):
    root = tmp_path / "project"
    path = root / "outputs" / "lesson"
    path.mkdir(parents=True)
    items = [{"index": 0, "start": 0., "end": 2., "speaker": "spk1", "text": "为什么？", "is_question": True},
             {"index": 1, "start": 3., "end": 5., "speaker": "spk2", "text": "因为阳光。", "is_question": False}]
    (path / "transcript.json").write_text(json.dumps({"utterances": items}), encoding="utf-8")
    (path / "metrics.json").write_text(json.dumps({"summary": {"total_duration_s": 10, "teacher": "spk1"}, "meta": {"audio": "A:/old/lesson.wav"}}), encoding="utf-8")
    monkeypatch.setattr(server, "OUTPUT_ROOT", root / "outputs")
    monkeypatch.setattr(server, "PROJECT_ROOT", root)
    return root, path, items


def test_manual_snapshot_preserves_original_and_recalculates(run):
    _, path, _ = run
    before = (path / "transcript.json").read_bytes()
    metric_before = (path / "metrics.json").read_bytes()
    save_review(path, [{"index": 1, "text": "因为光合作用。", "speaker": "spk1"}], "original", revision(path / "transcript.json"))
    assert (path / "transcript.json").read_bytes() == before
    assert (path / "metrics.json").read_bytes() == metric_before
    data = json.loads((path / "transcript_manual.json").read_text(encoding="utf-8"))
    assert data["utterances"][1]["decision_source"] == "manual"
    metrics = json.loads((path / "metrics_manual.json").read_text(encoding="utf-8"))
    assert metrics["summary"]["turn_switches"] == 0
    assert metrics["summary"]["teacher_talk_ratio_of_speech"] == 1
    assert (path / "transcript_manual.srt").exists()
    assert json.loads((path / "manual_review_log.json").read_text(encoding="utf-8"))[0]["changes"][0]["before"]["text"] == "因为阳光。"


def test_stale_review_is_rejected_even_when_original_unchanged(run):
    _, path, _ = run
    old = revision(path / "transcript.json")
    save_review(path, [{"index": 1, "text": "第一次修改。"}], "original", old)
    with pytest.raises(RuntimeError, match="转写已更新"):
        save_review(path, [{"index": 1, "text": "旧页面覆盖。"}], "original", old)


@pytest.mark.parametrize("patch", [{"start": -1}, {"end": 99}, {"end": 0}, {"text": ""}, {"speaker": "imagined"}, {"start": float("nan")}])
def test_invalid_edits_do_not_create_manual_files(run, patch):
    _, path, _ = run
    with pytest.raises(ValueError):
        save_review(path, [{"index": 1, **patch}], "original", revision(path / "transcript.json"))
    assert not (path / "transcript_manual.json").exists()


def test_audio_migration_uses_local_data_not_old_absolute_path(run):
    root, path, _ = run
    audio = root / "data" / "lecture" / "lesson.wav"
    audio.parent.mkdir(parents=True); audio.write_bytes(b"RIFF-test")
    assert resolve_audio(path, root) == audio


def test_pairing_is_bounded_and_never_reuses_an_answer(run):
    _, _, items = run
    pairs = interaction_pairs(items, "spk1")
    assert pairs[0]["latency_s"] == 1
    items[1]["start"] = 30
    assert interaction_pairs(items, "spk1")[0]["answer"] is None


def test_api_download_and_range_and_review(run):
    root, path, _ = run
    (path / "audio.wav").write_bytes(b"0123456789")
    client = TestClient(server.app)
    detail = client.get('/api/runs/lesson').json()
    assert detail['has_audio']
    audio = client.get('/api/audio/lesson', headers={'Range': 'bytes=2-5'})
    assert audio.status_code == 206 and audio.content == b'2345'
    assert client.get('/api/files/lesson', params={'name': '../metrics.json'}).status_code == 404
    response = client.post('/api/reviews/lesson', json={'revision': detail['revision'], 'changes': [{'index': 1, 'text': '人工核对。'}]})
    assert response.status_code == 200
    assert client.get('/api/runs/lesson?variant=manual').json()['utterances'][1]['text'] == '人工核对。'
    assert client.get('/api/files/lesson', params={'name':'transcript_manual.srt'}).status_code == 200


def test_upload_reads_model_and_pipeline_from_multipart_form(run, monkeypatch):
    import time
    _, path, _ = run
    received = {}
    def fake_process(audio, **kwargs):
        received.update(kwargs)
        return (None, None, None, None, None, None, [], str(path), 'disabled')
    monkeypatch.setattr(server, 'process_request', fake_process)
    client = TestClient(server.app)
    response = client.post('/api/tasks/new', files={'audio': ('lesson.wav', b'RIFF')},
                           data={'model': json.dumps({'enabled': False, 'model': 'form-model'}), 'pipeline_mode': 'enhanced'})
    assert response.status_code == 200
    task_id = response.json()['task_id']
    for _ in range(100):
        status = client.get(f'/api/tasks/{task_id}').json()
        if status['status'] in ('completed','failed'): break
        time.sleep(.01)
    assert status['status'] == 'completed'
    assert received['model']['model'] == 'form-model'
    assert received['pipeline_mode'] == 'enhanced'
    assert received['defer_completion'] is True


def test_cancelled_worker_cannot_emit_completion():
    from src.app.events import EventSink
    from src.app.task_runner import iter_task_events
    sink = EventSink('new_analysis')
    def work(bus):
        bus.request_cancel()
        return 'late result'
    list(iter_task_events('new_analysis', work, sink=sink))
    assert sink.snapshot().status == 'cancelled'
    assert not any(e.kind == 'task_completed' for e in sink.events())


def test_gpu_wav_migration_uses_packaged_work_audio(run):
    root, path, _ = run
    audio = root / "work" / "audio" / "lesson.wav"
    audio.parent.mkdir(parents=True)
    audio.write_bytes(b"RIFF-gpu-archive")
    assert resolve_audio(path, root) == audio
    (path / "audio.wav").write_bytes(b"RIFF-local")
    assert resolve_audio(path, root) == path / "audio.wav"

    # 同一迁移契约还覆盖未记录audio字段的历史MTD；侧记缺失或损坏时不猜源文件。
    (path / "audio.wav").unlink()
    metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
    metrics["meta"].pop("audio")
    (path / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    assert resolve_audio(path, root) is None
    (path / "audio_source.json").write_text(json.dumps({"audio": "old/lesson.wav"}), encoding="utf-8")
    assert resolve_audio(path, root) == audio
    (path / "audio_source.json").write_text("{broken", encoding="utf-8")
    assert resolve_audio(path, root) is None
