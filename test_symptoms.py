"""Synthetic contract regression only, no real data or model inference."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import pytest
from fastapi.testclient import TestClient
from research import CASES, FEATURES, Case, payload_for, contract, evaluate
from check_models import verify_blob, inventory, audit_local
from api import app

def complete():
    return {k:0 for k in FEATURES}

def test_feature_order_is_actual_24_not_historical_claim():
    assert len(FEATURES)==24 and len(set(FEATURES))==24
    assert FEATURES[:3]==("age","bmi","bp_systolic")
    assert FEATURES[-1]=="skin_issues"
    assert contract(dict(reversed(tuple(complete().items()))))["verdict"]=="contract_valid"

def test_absent_is_distinct_from_excluded_or_missing():
    payload=complete()
    assert contract(payload)["verdict"]=="contract_valid"
    payload["chest_pain"]=None
    assert contract(payload)["verdict"]=="review_required"
    del payload["chest_pain"]
    assert contract(payload)["issues"]==["missing_or_unknown:chest_pain"]

@pytest.mark.parametrize("value", [True,1.2,"0",float("nan"),float("inf"),10**400])
def test_malformed_flag_is_rejected(value):
    payload=complete();payload["fatigue"]=value
    assert contract(payload)["verdict"]=="rejected"

def test_unknown_field_is_redacted():
    payload=complete();payload["synthetic-sensitive-marker"]=1
    result=contract(payload)
    assert result["issues"]==["unexpected_fields"]
    assert "synthetic-sensitive-marker" not in str(result)

def test_fixed_evaluation_is_reproducible_no_model_metric():
    a,b=evaluate(),evaluate()
    assert a==b and a["total"]==17 and a["matched"]==17
    assert a["model_accuracy"] is None and not a["clinical_validation"] and not a["model_evaluated"]
    assert [a["splits"][s]["count"] for s in ("development","validation","held_out")]==[4,5,8]
    assert len({c["fixture_sha256"] for c in a["cases"]})==17

def test_duplicate_payload_and_id_are_rejected():
    original=CASES[0]
    alias=Case("new-case","held_out",original.changes,original.omissions,original.expected)
    with pytest.raises(ValueError,match="duplicate fixture payload"): evaluate(CASES+(alias,))
    with pytest.raises(ValueError,match="invalid fixture metadata"): evaluate(CASES+(original,))

def test_inventory_metadata_only():
    meta=inventory()
    assert len(meta["artifacts"])==6 and len(meta["datasets"])==7
    assert all(item["status"]=="not_inspected_not_loaded" for item in meta["artifacts"])
    assert meta["artifact_execution"]=="disabled"

def test_byte_identity_check_uses_synthetic_nonpickle_file(tmp_path):
    body=b"synthetic bytes not a model";path=tmp_path/"sample.pkl";path.write_bytes(body)
    digest=hashlib.sha1(f"blob {len(body)}\0".encode()+body).hexdigest()
    assert verify_blob(path,len(body),digest)=="byte_identity_match"
    assert verify_blob(path,len(body),"0"*40)=="blob_mismatch"
    assert verify_blob(path,len(body)+1,digest)=="size_mismatch"
    alias=tmp_path/"alias.pkl";alias.symlink_to(path)
    assert verify_blob(alias,len(body),digest)=="unsafe_path"
    assert verify_blob(tmp_path/"missing",len(body),digest)=="missing"
    assert all(item["status"]=="missing" for item in audit_local(tmp_path)["artifacts"])

def test_api_fixed_eval_and_disabled_prediction_no_pii_echo():
    client=TestClient(app)
    assert client.get("/health").json()["models_loaded"] is False
    r=client.get("/research/eval")
    assert r.status_code==200 and r.json()==evaluate()
    assert r.headers["Cache-Control"]=="no-store"
    assert client.get("/research/artifacts").json()==inventory()
    for route in ("/predict","/predict/simple"):
        response=client.post(route,json={"synthetic-marker":"must not echo"})
        assert response.status_code==410
        assert response.json()=={"error":"clinical_prediction_disabled","prediction_enabled":False}
        assert "synthetic-marker" not in response.text

def test_imports_no_pickle_or_provider_setup():
    # Import retired modules and active API in a clean subprocess without data files.
    result=subprocess.run([sys.executable,"-c","import api,agents,utils,data,app,sys; assert 'joblib' not in sys.modules; assert 'google.generativeai' not in sys.modules"],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
