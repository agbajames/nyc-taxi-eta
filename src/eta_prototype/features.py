from __future__ import annotations

import pandas as pd

from .data import DO_ZONE, PICKUP, PU_ZONE


def add_request_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    pickup = result[PICKUP]
    result["hour_of_week"] = (pickup.dt.dayofweek * 24 + pickup.dt.hour).astype("int16")
    result["od_key"] = result[PU_ZONE].astype("int32") * 1_000 + result[DO_ZONE].astype("int32")
    result["od_hour_key"] = result["od_key"].astype("int64") * 1_000 + result["hour_of_week"].astype("int64")
    result["pu_hour_key"] = result[PU_ZONE].astype("int32") * 1_000 + result["hour_of_week"].astype("int32")
    return result
