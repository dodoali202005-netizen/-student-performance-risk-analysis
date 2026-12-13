
import pandas as pd


def add_engineered_features(data):
    """Phase 2 features (unchanged). Needs G1 and G2, so use only when both grades are known."""
    data = data.copy()
    data["previous_grade_average"] = (data["G1"] + data["G2"]) / 2
    data["grade_progress"] = data["G2"] - data["G1"]
    data["total_alcohol_consumption"] = data["Dalc"] + data["Walc"]
    data["social_activity"] = data["freetime"] + data["goout"]
    return data


def add_behavioral_features(data):
    """Early-warning variant: only the two behavioural features, no prior grades."""
    data = data.copy()
    data["total_alcohol_consumption"] = data["Dalc"] + data["Walc"]
    data["social_activity"] = data["freetime"] + data["goout"]
    return data
