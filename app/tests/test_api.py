import csv
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.backend import main, replay

client = TestClient(main.app)


def png(mode="L", size=(40, 30)):
    out = io.BytesIO()
    Image.new(mode, size, 128).save(out, "PNG")
    return out.getvalue()


class FakePlugin:
    name = "fake"
    in_scope = True

    def status(self):
        return None

    def predict(self, image):
        assert image.dtype == np.uint8 and image.ndim == 2
        return {"score": 0.9, "mc_std": 0.02, "entropy": 0.47,
                "heatmap_png": png("RGB"), "in_scope": self.in_scope}


def test_replay_queue():
    r = client.post("/api/queue", json={})
    assert r.status_code == 200
    body = r.json()
    assert len(body["cases"]) == 120
    keys = [c["key"] for c in body["cases"]]
    assert keys == sorted(keys, reverse=True)
    assert {c["group"] for c in body["cases"]} == {"HIGH", "CHECK", "LOW"}
    assert body["impact"]["places"] > 10


def test_flagged_and_accuracy_match_the_table():
    with open(replay.RESULTS / "E0_none_s0" / "phase3.csv") as f:
        rows = [(float(r["mc_mean"]), r["label"] == "1")
                for r in csv.DictReader(f) if r["split"] == "test"]
    for thr in (0.5, 0.8, 0.95):
        sure = [(p >= 0.5) == tb for p, tb in rows if max(p, 1 - p) >= thr]
        body = client.post("/api/queue", json={"thr": thr}).json()
        assert body["flagged"] == pytest.approx(1 - len(sure) / len(rows))
        assert body["accuracy"] == pytest.approx(sum(sure) / len(sure))


def test_accuracy_is_hidden_when_too_few_cases_are_left():
    body = client.post("/api/queue", json={"thr": 0.9, "site": "montgomery"}).json()
    assert body["accuracy"] is None and body["flagged"] > 0.5


def test_prevalence():
    def ask(share):
        return client.post("/api/queue", json={"share": share}).json()["impact"]

    own = ask(None)
    assert ask(0.5) == own and not own["resampled"]
    assert ask(0.05)["resampled"] and ask(0.05)["tb"] == 3


def test_queue_uses_test_split_only():
    with open(replay.RESULTS / "E0_none_s0" / "phase3.csv") as f:
        val = {r["filename"][:-6] for r in csv.DictReader(f) if r["split"] == "val"}
    shown = {c["id"] for c in client.post("/api/queue", json={}).json()["cases"]}
    assert val and not val & shown


def test_response_does_not_reveal_the_diagnosis():
    for case in client.post("/api/queue", json={}).json()["cases"]:
        assert not case["id"].endswith(("_0", "_1"))
        assert not {"label", "filename"} & case.keys()


def test_threshold_changes_groups():
    def checks(**body):
        cases = client.post("/api/queue", json=body).json()["cases"]
        return {s: sum(c["group"] == "CHECK" for c in cases if c["source"] == s)
                for s in ("montgomery", "shenzhen")}

    low, high = checks(thr=0.5), checks(thr=0.95)
    assert sum(low.values()) == 0 < sum(high.values())
    mixed = checks(thr=0.5, site_thr={"montgomery": 0.95})
    assert mixed == {"shenzhen": 0, "montgomery": high["montgomery"]}


@pytest.mark.parametrize("body, code", [
    ({"run": "../configs"}, 404), ({"site": "nowhere"}, 404), ({"thr": 2}, 422),
    ({"share": 0}, 422), ({"share": 1}, 422),
])
def test_bad_queue_requests(body, code):
    assert client.post("/api/queue", json=body).status_code == code


def test_every_run_loads():
    for run in client.get("/api/runs").json()["runs"]:
        assert client.post("/api/queue", json={"run": run["name"]}).json()["cases"]


def test_site_curve():
    r = client.get("/api/site", params={"run": "E0_none_s0", "site": "shenzhen"}).json()
    assert r["n"] == 99
    assert r["points"][0]["coverage"] == 1
    assert r["points"][0]["error"] == pytest.approx(r["random"])
    coverage = [p["coverage"] for p in r["points"]]
    assert coverage == sorted(coverage, reverse=True)


def test_external_table(tmp_path, monkeypatch):
    run = tmp_path / "X_s0"
    run.mkdir()
    (run / "external_phase3.csv").write_text(
        "filename,label,prob,mc_mean,entropy,lung_frac\n"
        "0_Normal-10.png,0,0.1,0.1,0.4,\n1_Tuberculosis-3.png,1,0.9,0.9,0.4,\n")
    monkeypatch.setattr(replay, "RESULTS", tmp_path)
    cases = client.post("/api/queue", json={"run": "X_s0"}).json()["cases"]
    assert [c["source"] for c in cases] == ["external"] * 2
    assert not any("ormal" in c["id"] or "uberc" in c["id"] for c in cases)


def test_image_endpoint(tmp_path, monkeypatch):
    with open(replay.RESULTS / "E0_none_s0" / "phase3.csv") as f:
        name = next(r["filename"] for r in csv.DictReader(f) if r["split"] == "test")
    url = f"/api/image/E0_none_s0/{name[:-6]}"
    monkeypatch.setenv("TB_IMAGE_DIR", str(tmp_path))
    assert client.get(url).status_code == 404
    (tmp_path / name).write_bytes(png())
    r = client.get(url)
    assert r.status_code == 200 and name not in str(r.headers)
    shown = client.post("/api/queue", json={}).json()["cases"]
    assert [c["id"] for c in shown if c["has_image"]] == [name[:-6]]


def test_large_images_are_sent_small(tmp_path, monkeypatch):
    case = replay.load_run("E0_none_s0")[0]
    monkeypatch.setenv("TB_IMAGE_DIR", str(tmp_path))
    (tmp_path / f"{case['id']}_1.png").write_bytes(png(size=(3000, 2000)))
    r = client.get(f"/api/image/E0_none_s0/{case['id']}")
    assert Image.open(io.BytesIO(r.content)).size == (1024, 683)


@pytest.mark.parametrize("p, std, text", [
    (0.99, 0.01, "Very high TB score, steady over all 30 passes"),
    (0.97, 0.12, "Very high TB score, but it varied between passes"),
    (0.85, 0.02, "High TB score, steady over all 30 passes"),
    (0.85, 0.15, "High TB score, but it varied between passes"),
    (0.50, 0.25, "Unsure: the passes disagree"),
    (0.50, 0.02, "Unsure: a middling score"),
    (0.15, 0.12, "Low TB score, but it varied between passes"),
    (0.01, 0.01, "Very low TB score, steady over all 30 passes"),
    (0.01, None, "Very low TB score"),
])
def test_reason_follows_the_numbers(p, std, text):
    assert replay.reason(p, std) == text


def test_equal_scores_are_ordered_by_case_id(tmp_path, monkeypatch):
    run = tmp_path / "T_s0"
    run.mkdir()
    (run / "phase3.csv").write_text("split,filename,source,label,mc_mean\n" + "".join(
        f"test,CHNCXR_{i:04d}_0.png,shenzhen,0,0.9\n" for i in (7, 2, 9, 4)))
    monkeypatch.setattr(replay, "RESULTS", tmp_path)
    cases = client.post("/api/queue", json={"run": "T_s0"}).json()["cases"]
    assert [c["id"][-1] for c in cases] == ["2", "4", "7", "9"]


def test_live_without_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("TB_WEIGHTS", str(tmp_path / "E0_none_s0" / "none.h5"))
    monkeypatch.setattr(main, "plugin", main.TbVgg19())
    status = client.get("/api/live").json()
    assert not status["available"] and "not installed" in status["message"]
    assert client.post("/api/live", content=png()).status_code == 503
    assert client.post("/api/queue", json={}).status_code == 200


def test_live_prediction(monkeypatch):
    monkeypatch.setattr(main, "plugin", FakePlugin())
    body = client.post("/api/live?thr=0.8", content=png()).json()
    assert body["group"] == "HIGH" and body["in_scope"]
    assert body["image"].startswith("data:image/png") and body["heatmap"]


def test_live_rejects_other_files(monkeypatch):
    monkeypatch.setattr(main, "plugin", FakePlugin())
    assert client.post("/api/live", content=b"hello").status_code == 415
    assert client.post("/api/live", content=png()[:60]).status_code == 415


def test_upload_never_touches_disk(monkeypatch):
    import tempfile

    def fail(*args, **kwargs):
        raise AssertionError("upload was written to a temporary file")

    for name in ("SpooledTemporaryFile", "NamedTemporaryFile", "TemporaryFile", "mkstemp"):
        monkeypatch.setattr(tempfile, name, fail)
    monkeypatch.setattr(main, "plugin", FakePlugin())
    noise = np.random.default_rng(0).integers(0, 256, (1500, 1500), dtype=np.uint8)
    out = io.BytesIO()
    Image.fromarray(noise).save(out, "PNG")
    assert len(out.getvalue()) > 2_000_000
    assert client.post("/api/live", content=out.getvalue()).status_code == 200


def test_metadata_and_16_bit():
    jpeg = io.BytesIO()
    exif = Image.Exif()
    exif[0x010E] = "PATIENT NAME"
    Image.new("L", (20, 20), 50).save(jpeg, "JPEG", exif=exif)
    assert b"PATIENT NAME" in jpeg.getvalue()
    assert b"PATIENT NAME" not in main._preview(main.read_image(jpeg.getvalue()))

    deep = io.BytesIO()
    Image.fromarray(np.full((8, 8), 32768, dtype=np.uint16)).save(deep, "PNG")
    assert (main.read_image(deep.getvalue()) == 128).all()


def test_page_has_the_banner():
    assert ("Research prototype. Not a medical device. Does not diagnose."
            in client.get("/").text)
