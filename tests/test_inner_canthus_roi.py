import os
import sys
import pytest

# Add parent directory to path to import thermal_analysis
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thermal_analysis import analyze_single_image

# Find a valid test image
DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data set')
TEST_IMAGE = None
if os.path.exists(DATASET_DIR):
    for f in os.listdir(DATASET_DIR):
        if f.lower().endswith(('.png', '.jpg', '.jpeg')):
            TEST_IMAGE = os.path.join(DATASET_DIR, f)
            break

@pytest.mark.skipif(TEST_IMAGE is None, reason="No test images found in 'data set' directory")
def test_inner_canthus_roi_validity():
    result = analyze_single_image(TEST_IMAGE, debug=False)
    
    assert "error" not in result, f"Analysis failed: {result.get('error')}"
    
    # 1. Face mask pixel count > 0
    assert result['face_mask_pixels'] > 0, "Face mask should have pixels"
    
    # 2. Inner Canthus mask non-empty subset of face mask (if not failed or fully occluded)
    if result['canthus_stage'] != 'failed' and not result.get('occlusion_detected'):
        assert result['inner_mask_pixels'] > 0, "Inner canthus mask should not be empty"
        assert result['inner_mask_pixels'] <= result['face_mask_pixels'], "Inner canthus mask must be a subset of face mask"
        
        # 3. Temperatures fall within [20.0, 42.0]°C
        if result['inner_canthus_temp_c'] is not None:
            assert 20.0 <= result['inner_canthus_temp_c'] <= 42.0, f"Inner canthus temp {result['inner_canthus_temp_c']} out of bounds"
