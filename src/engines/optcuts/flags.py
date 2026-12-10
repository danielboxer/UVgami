PRIORITY_VALUES = {"LESS_STRETCH": "4.05", "BALANCED": "4.2", "FEWER_SEAMS": "5.0"}
SPLIT_TARGETS = {"LESS_STRETCH": 0.6, "BALANCED": 0.5, "FEWER_SEAMS": 0.4}


def bound_args(priority):
    return ["-u", PRIORITY_VALUES[priority]]
