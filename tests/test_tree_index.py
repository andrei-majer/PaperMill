from core.tree_index import _sanitize_page_ranges


def test_fills_missing_end_page_from_next_sibling():
    sections = [
        {"title": "A", "start_page": 1},
        {"title": "B", "start_page": 5},
    ]
    out = _sanitize_page_ranges(sections, total_pages=10)
    assert out[0]["end_page"] == 4
    assert out[1]["end_page"] == 10  # last sibling falls back to the bound


def test_fixes_decreasing_range_like_12_to_11():
    # Reproduces the observed TR-03183-1 tree: "3.4 Timeline [12-11]" next to
    # "3.5 Concepts [12-12]" (a duplicate start) then "3.6 ... [13-14]".
    sections = [
        {"title": "3.4 Timeline", "start_page": 12, "end_page": 11},
        {"title": "3.5 Concepts", "start_page": 12, "end_page": 12},
        {"title": "3.6 Obligations", "start_page": 13, "end_page": 14},
    ]
    out = _sanitize_page_ranges(sections, total_pages=79)
    assert out[0]["start_page"] == 12
    assert out[0]["end_page"] == 12  # skips the duplicate-start tie, lands on the real next start (13) - 1
    assert out[1]["end_page"] == 12
    assert out[2] == {"title": "3.6 Obligations", "start_page": 13, "end_page": 14}


def test_negative_end_page_is_clamped_not_propagated():
    # Reproduces "3.9 Essential Requirements [18, -1]".
    sections = [{"title": "3.9", "start_page": 18, "end_page": -1}]
    out = _sanitize_page_ranges(sections, total_pages=79)
    assert out[0]["end_page"] >= out[0]["start_page"]
    assert out[0]["end_page"] <= 79


def test_zero_start_page_is_clamped_to_one_not_left_invalid():
    # Reproduces "3.10 Consequences [0-64]", which then fed a bogus 65-page
    # span into subdivision and produced subsections unrelated to the title.
    sections = [{"title": "3.10", "start_page": 0, "end_page": 64}]
    out = _sanitize_page_ranges(sections, total_pages=79)
    assert out[0]["start_page"] == 1
    assert out[0]["end_page"] == 64


def test_children_are_clamped_to_parent_end_not_total_pages():
    sections = [{
        "title": "Parent", "start_page": 10, "end_page": 20,
        "children": [{"title": "Child", "start_page": 15, "end_page": 999}],
    }]
    out = _sanitize_page_ranges(sections, total_pages=500)
    assert out[0]["children"][0]["end_page"] == 20


def test_missing_start_page_defaults_to_one():
    sections = [{"title": "No start", "end_page": 5}]
    out = _sanitize_page_ranges(sections, total_pages=10)
    assert out[0]["start_page"] == 1
    assert out[0]["end_page"] == 5


def test_end_page_inference_scans_for_a_later_start_not_just_the_next_index():
    # A's own end_page is missing; the very next sibling in list order (B)
    # would give a wrong boundary if index+1 were trusted blindly here. This
    # asserts the scan finds the first *later* start_page, per current
    # semantics — i.e. B's start_page - 1.
    sections = [
        {"title": "A", "start_page": 1},
        {"title": "B", "start_page": 3},
        {"title": "C", "start_page": 2, "end_page": 2},
    ]
    out = _sanitize_page_ranges(sections, total_pages=10)
    assert out[0]["end_page"] == 2
