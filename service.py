import numpy as np
import bentoml
from bentoml.io import NumpyNdarray

# Load the model runner
iris_clf_runner = bentoml.sklearn.get("iris_clf:latest").to_runner()

# Create the BentoService
svc = bentoml.Service("iris_classifier", runners=[iris_clf_runner])

# Define API endpoint
@svc.api(input=NumpyNdarray(), output=NumpyNdarray())
def classify(input_series: np.ndarray) -> np.ndarray:
    return iris_clf_runner.predict.run(input_series)
