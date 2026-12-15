from tperf.common import record


def test_instance_type_override(monkeypatch):
    monkeypatch.setenv("TPERF_INSTANCE_TYPE", "g5.8xlarge")
    monkeypatch.setattr(
        record.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("IMDS"))
    )
    assert record.instance_type() == "g5.8xlarge"


def test_instance_type_without_metadata_service(monkeypatch):
    monkeypatch.delenv("TPERF_INSTANCE_TYPE", raising=False)

    def unreachable(*a, **k):
        raise OSError("no route")

    monkeypatch.setattr(record.urllib.request, "urlopen", unreachable)
    assert record.instance_type() == ""
