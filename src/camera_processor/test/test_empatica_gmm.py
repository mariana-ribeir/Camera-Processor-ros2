import numpy as np
import pandas as pd

from camera_processor.helpers.empatica_gmm import predict_rows


class IdentityScaler:
    def transform(self, features):
        return features.to_numpy()


class ClusterEightModel:
    def predict(self, features):
        return np.array([8])

    def predict_proba(self, features):
        probabilities = np.zeros((1, 9))
        probabilities[0, 8] = 1.0
        return probabilities


def test_cluster_eight_prediction_uses_intense_activity_label():
    dataframe = pd.DataFrame(
        {'timestamp_unix': [1_795_100_400_000], 'feature': [1.0]}
    )
    model_bundle = {
        'scaler': IdentityScaler(),
        'pca': None,
        'use_pca': False,
        'model': ClusterEightModel(),
    }

    result = predict_rows(
        dataframe,
        pd.Series([True]),
        ['feature'],
        model_bundle,
    )

    assert result.loc[0, 'cluster'] == 8
    assert result.loc[0, 'label'] == 'Intense Physical Activity'
