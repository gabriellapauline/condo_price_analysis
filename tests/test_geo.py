import pytest

from condo import geo


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


STATION = {"type": "node", "lat": 1.3005, "lon": 103.8005, "tags": {"railway": "station", "station": "subway", "name": "Somewhere"}}


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CONDO_DATA_DIR", str(tmp_path))


def serve(monkeypatch, bodies):
    """Make requests.post answer from `bodies` in order; return the list of URLs asked."""
    asked = []

    def post(url, **kw):
        asked.append(url)
        return FakeResponse(bodies[len(asked) - 1])

    monkeypatch.setattr(geo.requests, "post", post)
    return asked


def test_timeout_remark_falls_through_to_the_next_mirror(monkeypatch):
    asked = serve(monkeypatch, [
        {"elements": [], "remark": 'runtime error: Query timed out in "query" at line 1 after 61 seconds.'},
        {"elements": [STATION]},
    ])
    found = geo.nearby_amenities(1.3, 103.8)
    assert len(asked) == 2
    assert found.category.tolist() == ["MRT/LRT station"]


def test_all_mirrors_remarking_an_error_raises(monkeypatch):
    serve(monkeypatch, [{"elements": [], "remark": "runtime error: out of memory"}] * 3)
    with pytest.raises(RuntimeError, match="all Overpass mirrors failed"):
        geo.nearby_amenities(1.3, 103.8)


def test_empty_result_is_not_cached(monkeypatch):
    asked = serve(monkeypatch, [{"elements": []}, {"elements": [STATION]}])
    assert geo.nearby_amenities(1.3, 103.8).empty
    assert len(geo.nearby_amenities(1.3, 103.8)) == 1
    assert len(asked) == 2


def test_non_empty_result_is_cached(monkeypatch):
    asked = serve(monkeypatch, [{"elements": [STATION]}])
    geo.nearby_amenities(1.3, 103.8)
    geo.nearby_amenities(1.3, 103.8)
    assert len(asked) == 1
