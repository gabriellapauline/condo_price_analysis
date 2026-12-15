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


@pytest.mark.parametrize(
    "tags, expected",
    [
        ({"railway": "station", "station": "subway"}, "MRT/LRT station"),
        ({"railway": "station", "station": "light_rail"}, "MRT/LRT station"),
        ({"railway": "station", "station": "monorail"}, None),
        ({"railway": "station"}, None),
        ({"amenity": "school", "name": "Some Secondary School"}, "School"),
        ({"amenity": "food_court"}, "Hawker/food court"),
        ({"amenity": "marketplace"}, "Hawker/food court"),
        ({"amenity": "doctors"}, "Clinic/hospital"),
        ({"shop": "supermarket"}, "Supermarket"),
        ({"shop": "mall"}, "Mall"),
        ({"leisure": "park"}, "Park"),
        ({"leisure": "pitch"}, None),
        ({}, None),
    ],
)
def test_tag_categorisation(tags, expected):
    assert geo._category(tags) == expected


def test_primary_schools_are_relabelled_separately():
    tags = {"amenity": "school", "name": "Tao Nan Primary School"}
    assert geo._category(tags) == "School"
    assert geo._relabel_primary_school("School", tags) == "Primary school"
    assert geo._relabel_primary_school("Park", {"name": "Primary Park"}) == "Park"


def test_every_amenity_is_in_the_overpass_query_and_matches_itself():
    query = geo._overpass_query(1.3, 103.8, 1500)
    for amenity in geo.AMENITIES:
        assert amenity.overpass_filter() in query
        sample = {k: v[0] for k, v in amenity.tags.items()}
        assert geo._category(sample) == amenity.label
    assert '["amenity"~"^(food_court|marketplace)$"]' in query
