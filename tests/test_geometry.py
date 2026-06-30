from backend.services.geometry import rotated_box_polygon, standard_age_range


def test_rotated_polygon_has_four_points():
    points = rotated_box_polygon(100, 100, 40, 60, 15)
    assert len(points) == 4
    assert all("x" in point and "y" in point for point in points)


def test_age_ranges():
    assert standard_age_range(10) == "0-12"
    assert standard_age_range(18) == "13-19"
    assert standard_age_range(25) == "20-29"
    assert standard_age_range(65) == "60+"
