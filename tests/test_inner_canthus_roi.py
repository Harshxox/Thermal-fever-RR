import numpy as np

from thermal_analysis import analyze_thermal_frame, patch_bounds


def test_hot_eye_region_cannot_supply_forehead_temperature():
    image = np.full((120, 160, 3), 50, np.uint8)
    image[50:80] = 250
    point = (.5, .25)
    x, y, r, b = patch_bounds(image.shape, point)
    image[y:b, x:r] = 110
    result = analyze_thermal_frame(image, point=point)
    assert result["forehead_brightness"] == 110
    assert result["temperature_status"] == "display_only"
    assert result["forehead_skin_temp_c"] is None
    assert result["fever_detected"] is None
    assert "inner_canthus_temp_c" not in result
