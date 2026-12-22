import json
import struct
import zlib
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from keystone.animal_reid import AnimalShadow
from keystone.config import Config
from keystone.web_ui import create_status_app

VECTOR = np.eye(1, 512)[0]
PHOTO = Image.new("RGB", (72, 81), "green")


@pytest.fixture
def shadow(tmp_path):
    cfg = Config(state_dir=tmp_path)
    cfg.animal_reid.shadow = True
    cfg.animal_reid.review_limit = 2
    return AnimalShadow(cfg)


def record(store, key):
    store.record(
        dict(
            detectionId=key,
            eventId="evt",
            trackerID=1,
            keyMomentMs=4500,
            cameraId="cam",
            identity="unknown",
            score=0.2,
            margin=0.01,
        ),
        PHOTO,
        VECTOR,
    )


async def test_dashboard_roundtrip(shadow, monkeypatch):
    app = create_status_app(dict, list, animal_shadow=shadow)
    headers = {"X-Keystone-Review": "1"}
    url = "/api/animals"
    async with TestClient(TestServer(app)) as client:
        assert (await client.post(url, json={})).status == 403
        assert (
            await client.post(url, headers=headers | {"Origin": "https://example.org"}, json={})
        ).status == 403

        async def change(action, status=200, **kwargs):
            res = await client.post(url, headers=headers, json=dict(action=action, **kwargs))
            assert res.status == status
            return await res.json()

        await change("create", 400, name="Test", species="other")
        state = await change("create", name="Test", species="dog")
        key = state["animals"][0]["id"]
        state = await change("rename", name="Edited", id=key, species="dog")
        assert state["animals"][0] == dict(
            name="Edited",
            id=key,
            species="dog",
            refs=[],
            limits=dict(min_similarity=None, min_margin=None, single_min_similarity=None),
        )
        record(shadow.store, "one")
        for review in ("unsure", "invalid", "foreign", key):
            state = await change("review", id="one", review=review)
            assert state["detections"][0]["identity"] == "unknown"
            assert state["detections"][0]["review"] == review
            assert not state["animals"][0]["refs"]
        assert "vector" not in json.dumps(state)
        embed = Mock(return_value=VECTOR)
        monkeypatch.setattr(shadow, "_embed", embed)
        state = await change("promote", id="one", animal=key)
        embed.assert_not_called()
        await change("promote", 400, id="one", animal=key)
        ref = state["animals"][0]["refs"][0]["id"]
        image = await client.get(url + "/refs/" + ref)
        assert image.headers["Cache-Control"] == "no-store"
        assert Image.open(BytesIO(await image.read())).tobytes() == PHOTO.tobytes()
        await change("remove", id=ref)
        assert (await client.get(url + "/refs/" + ref)).status == 404
        buf = BytesIO()
        PHOTO.save(buf, "PNG")
        for _ in range(3):
            assert (
                await client.post(url + "/" + key + "/photo", headers=headers, data=buf.getvalue())
            ).status == 200
        assert shadow.store.gallery()[key].shape == (3, 512)
        await change("delete", 400, id=key)
        assert not (await change("delete", id=key, confirm=True))["animals"]
        assert not shadow.store.gallery()


@pytest.mark.parametrize("proxied", [False, True])
async def test_animal_review_origin(shadow, proxied):
    if proxied:
        shadow.config.web.external_origin = "https://dashboard.example"
    app = create_status_app(dict, list, animal_shadow=shadow)
    async with TestClient(TestServer(app)) as client:
        async def post(origin, **headers):
            response = await client.post(
                "/api/animals", headers={"Host": "dashboard.example", "Origin": origin, **headers},
                json={"action": "create", "name": "Maple", "species": "cat"},
            )
            return response.status

        review = {"X-Keystone-Review": "1"}
        origin = "https://dashboard.example" if proxied else "http://dashboard.example"
        assert await post(origin) == 403
        assert await post(origin, **review) == 200
        assert await post(origin + ":8443", **review) == 403
        assert await post("null", **review) == 403
        spoofed = {
            "Forwarded": "host=other.example;proto=https",
            "X-Forwarded-Host": "other.example",
            "X-Forwarded-Proto": "https",
        }
        assert await post("https://other.example", **review, **spoofed) == 403
        if proxied:
            assert await post("http://dashboard.example", **review) == 403
        else:
            assert await post("https://dashboard.example", **review, **{"X-Forwarded-Proto": "https"}) == 403


async def test_animal_review_accepts_every_configured_origin(shadow):
    """Remote HTTPS and local HTTP URLs of the same dashboard can both edit (issue #457)."""
    shadow.config.web.external_origin = "https://dashboard.example"
    shadow.config.web.external_origins = ["http://192.0.2.10:8088", "https://ha.example:8443"]
    app = create_status_app(dict, list, animal_shadow=shadow)
    async with TestClient(TestServer(app)) as client:
        async def post(origin, **headers):
            response = await client.post(
                "/api/animals", headers={"Origin": origin, **headers},
                json={"action": "create", "name": "Maple", "species": "cat"},
            )
            return response.status

        review = {"X-Keystone-Review": "1"}
        for origin in ("https://dashboard.example", "http://192.0.2.10:8088", "https://ha.example:8443"):
            assert await post(origin, **review) == 200
            assert await post(origin) == 403  # the review header is still required
        for origin in (
            "http://dashboard.example",  # same host, other scheme
            "https://dashboard.example:8443",  # same host, other port
            "http://192.0.2.10",  # other port
            "https://192.0.2.10:8088",  # other scheme
            "https://other.example",
            "null",
        ):
            assert await post(origin, **review) == 403
        spoofed = {"Forwarded": "host=other.example;proto=https", "X-Forwarded-Host": "other.example"}
        assert await post("https://other.example", **review, **spoofed) == 403


async def test_animal_review_origins_behind_prefixed_proxy(shadow):
    """A proxy path prefix never reaches the Origin header, so only scheme, host and port matter."""
    shadow.config.web.external_origins = ["https://remote.example", "http://192.0.2.10:8123"]
    app = create_status_app(dict, list, animal_shadow=shadow)
    async with TestClient(TestServer(app)) as client:
        for origin in ("https://remote.example", "http://192.0.2.10:8123"):
            response = await client.post(
                "/api/animals",
                headers={
                    "Origin": origin,
                    "X-Keystone-Review": "1",
                    "Referer": f"{origin}/api/hassio_ingress/session/",
                    "X-Ingress-Path": "/api/hassio_ingress/session",
                },
                json={"action": "create", "name": origin, "species": "cat"},
            )
            assert response.status == 200


async def test_animal_review_origins_list_alone_replaces_same_origin_fallback(shadow):
    shadow.config.web.external_origins = ["https://dashboard.example"]
    app = create_status_app(dict, list, animal_shadow=shadow)
    async with TestClient(TestServer(app)) as client:
        async def post(origin):
            response = await client.post(
                "/api/animals", headers={"Host": "local.example", "Origin": origin, "X-Keystone-Review": "1"},
                json={"action": "create", "name": "Maple", "species": "cat"},
            )
            return response.status

        assert await post("https://dashboard.example") == 200
        assert await post("http://local.example") == 403
        assert await post("") == 403  # an empty Origin header is not the same as a missing one


async def test_animal_review_missing_origin_still_needs_review_header(shadow):
    shadow.config.web.external_origins = ["https://dashboard.example"]
    app = create_status_app(dict, list, animal_shadow=shadow)
    async with TestClient(TestServer(app)) as client:
        body = {"action": "create", "name": "Maple", "species": "cat"}
        assert (await client.post("/api/animals", json=body)).status == 403
        assert (await client.post("/api/animals", headers={"X-Keystone-Review": "1"}, json=body)).status == 200


def _oversized_png() -> bytes:
    """A valid PNG whose header claims 20000x20000 px, past Pillow's decompression-bomb limit.

    Pillow raises DecompressionBombError (an Exception, not a ValueError) from Image.open()
    for this header, before any pixel data is read.
    """

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", 20000, 20000, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00"))
        + chunk(b"IEND", b"")
    )


def test_upload_rejects_decompression_bomb_header(shadow):
    with pytest.raises(ValueError, match="Image too large"):
        shadow.upload("any-animal", _oversized_png())


async def test_oversized_image_header_returns_400(shadow):
    app = create_status_app(dict, list, animal_shadow=shadow)
    async with TestClient(TestServer(app)) as client:
        created = await client.post(
            "/api/animals",
            headers={"X-Keystone-Review": "1"},
            json={"action": "create", "name": "Maple", "species": "cat"},
        )
        key = (await created.json())["animals"][0]["id"]
        response = await client.post(
            f"/api/animals/{key}/photo", headers={"X-Keystone-Review": "1"}, data=_oversized_png()
        )
        assert response.status == 400


async def test_network_allowlist_applies_to_animals(shadow):
    app = create_status_app(dict, list, animal_shadow=shadow, allowed_clients=["192.0.2.0/24"])
    async with TestClient(TestServer(app)) as client:
        assert (await client.get("/api/animals")).status == 403
        assert (await client.get("/api/animals/refs/test")).status == 403


def test_retention_and_revision(shadow):
    store = shadow.store
    store.change(dict(action="create", name="Pet", species="cat"))
    owner = store.snapshot()["animals"][0]["id"]
    record(store, "neg")
    store.change(dict(action="review", id="neg", review="foreign"))
    record(store, "positive")
    store.change(dict(action="review", id="positive", review=owner))
    with store.transaction() as db:
        db.execute("UPDATE detections SET model='different' WHERE id='positive'")
    with pytest.raises(ValueError):
        store.change(dict(action="promote", id="positive", animal=owner))
    with store.transaction() as db:
        db.execute("UPDATE detections SET model=? WHERE id='positive'", (store.model,))
    store.change(dict(action="promote", id="positive", animal=owner))
    for key in ("first", "second", "third"):
        record(store, key)
    assert store.photo("detections", "first") is None
    assert store.photo("detections", "second")
    with store.transaction() as db:
        db.execute("UPDATE detections SET created=1")
    store.prune()
    assert store.photo("detections", "neg")
    assert not store.photo("detections", "second")
    assert store.snapshot()["animals"][0]["refs"][0]["photo"]
    assert len(store.snapshot()["detections"]) == 2


def test_metadata_only_history_and_storage_error(shadow, monkeypatch):
    shadow.directory.mkdir()
    log = shadow.directory / "results.jsonl"
    log.write_text(
        json.dumps(dict(eventId="old", identity="unknown", keyMomentMs=2000000000000)) + "\n"
    )
    row = shadow.store.snapshot()["detections"][0]
    assert not row["photo"]
    monkeypatch.setattr(shadow, "_embed", lambda *_: VECTOR)
    monkeypatch.setattr(shadow.store, "record", Mock(side_effect=OSError("storage")))
    buf = BytesIO()
    PHOTO.save(buf, "PNG")
    shadow._process({"eventId": "new"}, buf.getvalue(), (0, 0, 0.5, 0.5))
    assert json.loads(log.read_text().splitlines()[-1])["identity"] == "unknown"
    assert len(AnimalShadow(shadow.config).store.snapshot()["detections"]) == 1
