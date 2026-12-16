import numpy as np
import pytest
from src.training.frozen_head import matching_features


def test_frozen_matching_feature_shape_and_definition():
    image = np.array([[1.,0.], [0.,1.]], dtype=np.float32)
    text = np.array([[0.,1.], [0.,1.]], dtype=np.float32)
    features = matching_features(image,text)
    assert features.shape == (2,5)
    np.testing.assert_array_equal(features, [[0,0,1,1,0], [0,1,0,0,1]])
    assert features.dtype == np.float32
    with pytest.raises(ValueError,match="aligned"):
        matching_features(image,text[:1])
    with pytest.raises(ValueError,match="nonfinite"):
        matching_features(image,[[np.nan,1],[0,1]])
