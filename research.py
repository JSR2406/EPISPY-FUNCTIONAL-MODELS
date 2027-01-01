"""Deterministic structural research harness, not a medical predictor.

All cases use invented numeric placeholders. Their labels describe input
contract behavior only, never disease, personal risk or a real patient.
"""
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from typing import Mapping
import json

# The historical feature order contained 24, not the documented 22 fields.
FEATURES = (
    "age","bmi","bp_systolic",
    "latitude","longitude","aqi","temperature_c","humidity",
    "smoking_status","alcohol_weekly","exercise_hours","sleep_hours",
    "occupation_risk","family_history_count",
    "chest_pain","shortness_of_breath","fatigue","vision_blur",
    "frequent_urination","high_thirst","weight_loss","headaches","dizziness","skin_issues",
)
FLAGS = frozenset(FEATURES[14:])
CODES = {"smoking_status": {0,1,2}, "occupation_risk": {0,1,2}, "family_history_count": {0,1,2,3}}
VERDICTS = ("contract_valid", "review_required", "rejected")
SPLITS = ("development", "validation", "held_out")
FIXTURE_VERSION = "synthetic-contract-v1"

def contract(payload: Mapping):
    """Validate only structural input; never compute medical scores."""
    if not isinstance(payload, Mapping) or any(type(k) is not str for k in payload):
        return {"verdict": "rejected", "issues": ["invalid_object"], "feature_count": len(FEATURES)}
    unknown = set(payload) - set(FEATURES)
    if unknown:
        return {"verdict": "rejected", "issues": ["unexpected_fields"], "feature_count": len(FEATURES)}
    invalid, missing = [], []
    for field in FEATURES:
        if field not in payload or payload[field] is None:
            missing.append(field)
            continue
        value = payload[field]
        if type(value) not in (int,float):
            invalid.append(field)
            continue
        # Reject giant ints rather than coercing them through float.
        if type(value) is int and abs(value) > 2**53:
            invalid.append(field)
            continue
        if not isfinite(value) or (field in FLAGS and (type(value) is not int or value not in {0,1})) or (
                field in CODES and (type(value) is not int or value not in CODES[field])):
            invalid.append(field)
    if invalid:
        return {"verdict": "rejected", "issues": [f"invalid:{k}" for k in invalid], "feature_count": len(FEATURES)}
    if missing:
        return {"verdict": "review_required", "issues": [f"missing_or_unknown:{k}" for k in missing], "feature_count": len(FEATURES)}
    return {"verdict": "contract_valid", "issues": [], "feature_count": len(FEATURES)}

@dataclass(frozen=True)
class Case:
    id: str
    split: str
    changes: tuple[tuple[str, object], ...]
    omissions: tuple[str, ...]
    expected: str

# Hand-labeled input contract cases; no fitting or threshold tuning.
CASES = (
    Case("dev-complete","development",(("age",1),),(),"contract_valid"),
    Case("dev-missing","development",(("bmi",2),),("aqi",),"review_required"),
    Case("dev-wrong-type","development",(("bmi","invalid"),),(),"rejected"),
    Case("dev-invalid-flag","development",(("fatigue",2),),(),"rejected"),
    Case("val-zero","validation",(("age",2),("fatigue",0)),(),"contract_valid"),
    Case("val-one","validation",(("age",3),("fatigue",1)),(),"contract_valid"),
    Case("val-unknown","validation",(("age",4),("fatigue",None)),(),"review_required"),
    Case("val-bool","validation",(("age",5),("fatigue",True)),(),"rejected"),
    Case("val-unknown-key","validation",(("age",6),("unexpected",1)),(),"rejected"),
    Case("hold-reordered","held_out",(("age",7),("skin_issues",1)),(),"contract_valid"),
    Case("hold-absent","held_out",(("age",8),("chest_pain",0)),(),"contract_valid"),
    Case("hold-unknown-context","held_out",(("age",9),("latitude",None),("aqi",None)),(),"review_required"),
    Case("hold-missing-flag","held_out",(("age",10),),("chest_pain",),"review_required"),
    Case("hold-missing-and-invalid","held_out",(("age",11),("smoking_status",9)),("aqi",),"rejected"),
    Case("hold-code-fraction","held_out",(("age",12),("occupation_risk",1.5)),(),"rejected"),
    Case("hold-bad-flag","held_out",(("age",13),("skin_issues","1")),(),"rejected"),
    Case("hold-unknown-code","held_out",(("age",14),("family_history_count",None)),(),"review_required"),
)

def payload_for(case):
    # Placeholders are deliberately not clinically plausible or interpreted.
    payload = {key: 0 for key in FEATURES}
    payload.update(dict(case.changes))
    for key in case.omissions:
        del payload[key]
    if case.id == "hold-reordered":
        return dict(reversed(tuple(payload.items())))
    return payload

def digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def evaluate(cases=CASES):
    """Run fixed synthetic contract cases with duplicate-split protection."""
    report = {split: {"count":0,"matched":0,"confusion":{a:{b:0 for b in VERDICTS} for a in VERDICTS}} for split in SPLITS}
    seen_ids, seen_payloads, results = set(),set(),[]
    for case in cases:
        if case.id in seen_ids or case.split not in SPLITS or case.expected not in VERDICTS:
            raise ValueError("invalid fixture metadata")
        seen_ids.add(case.id)
        payload = payload_for(case)
        fingerprint = digest(payload)
        if fingerprint in seen_payloads:
            raise ValueError("duplicate fixture payload across evaluation")
        seen_payloads.add(fingerprint)
        actual = contract(payload)["verdict"]
        item = {"id":case.id,"split":case.split,"fixture_sha256":fingerprint,"expected":case.expected,"actual":actual}
        results.append(item)
        split = report[case.split]
        split["count"] += 1
        split["matched"] += int(actual == case.expected)
        split["confusion"][case.expected][actual] += 1
    if not all(report[s]["count"] for s in SPLITS):
        raise ValueError("every evaluation split must be present")
    return {"fixture_version":FIXTURE_VERSION,"fixture_sha256":digest([{k:v for k,v in item.items() if k!="actual"} for item in results]),
            "report_sha256":digest(results),"feature_order_sha256":digest(FEATURES),
            "feature_count":len(FEATURES),"synthetic_only":True,"clinical_validation":False,
            "model_evaluated":False,"model_accuracy":None,"prediction_enabled":False,
            "total":len(results),"matched":sum(x["expected"]==x["actual"] for x in results),
            "splits":report,"cases":results}

if __name__ == "__main__":
    print(json.dumps(evaluate(),sort_keys=True,indent=2))
