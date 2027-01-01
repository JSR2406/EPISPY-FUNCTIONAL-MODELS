"""Historical health-label generator and artifact training are disabled.

The active research.py fixture generator uses invented structural contract
cases only. No datasets are loaded, no estimator is trained, no artifact is
written. The historical data.py is available in repository history.
"""
from research import CASES, payload_for

def synthetic_contract_cases():
    return tuple((case.id,case.split,case.expected,payload_for(case)) for case in CASES)

if __name__=="__main__":
    raise SystemExit("Historical training disabled. Use python research.py for synthetic contract evaluation.")
