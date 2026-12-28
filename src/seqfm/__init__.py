"""SeqFM: a time-series foundation model for probabilistic forecasting (INIT Grupa).

    from seqfm import SeqFMPipeline
    pipe = SeqFMPipeline.from_pretrained("init-grupa/SeqFM-25M")
    fc = pipe.predict([series], prediction_length=24, freq="h")
"""

from .covariates import encode_covariate, encode_known
from .hub import load_model, save_pretrained
from .pipeline import Forecast, SeqFMPipeline

__version__ = "1.0.0"
__all__ = ["SeqFMPipeline", "Forecast", "load_model", "save_pretrained", "encode_covariate", "encode_known",
           "__version__"]
