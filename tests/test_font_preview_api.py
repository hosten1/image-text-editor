"""Font preview / bundled-font endpoints used by the "相似字体" cards."""
import app as appmod


def test_bundled_fonts_listed_and_served():
    client = appmod.app.test_client()
    r = client.get("/api/fonts/bundled")
    assert r.status_code == 200
    fonts = r.get_json()["fonts"]
    names = [f["name"] for f in fonts]
    assert "ZenOldMincho-Regular" in names, names
    url = next(f["url"] for f in fonts if f["name"] == "ZenOldMincho-Regular")
    r2 = client.get(url)
    assert r2.status_code == 200
    assert len(r2.data) > 100000


def test_font_preview_returns_png():
    client = appmod.app.test_client()
    r = client.get("/api/font-preview?family=Songti&text=130/90mmHg&size=30")
    assert r.status_code == 200
    assert r.mimetype == "image/png"
    assert r.data[:8] == b"\x89PNG\r\n\x1a\n"
    assert "max-age" in r.headers.get("Cache-Control", "")


def test_font_preview_handles_unknown_family():
    client = appmod.app.test_client()
    r = client.get("/api/font-preview?family=NoSuchFontXYZ&text=abc")
    assert r.status_code == 200
    assert r.mimetype == "image/png"
