import copy

import pytest

from macro import catalog as c

BASE = {"id": "X", "name": "이름", "source": "ecos", "code": "1/2", "cycle": "M", "unit": "%", "agent": "growth"}


def one(**over):
    return {"indicators": [{**BASE, **over}]}


def test_real_catalog_loads_and_covers_all_agents():
    cat = c.load()
    assert len(cat) >= 40
    six = {"inflation", "growth", "labor", "financial", "global", "centralbank"}
    assert six <= {i.agent for i in c.active()}
    assert all(i.code for i in c.active())
    assert "KR_BASE_RATE" in cat and not cat["KR_CARD_LOAN"].active


def test_parse_ok_defaults():
    ind = c.parse(one())["X"]
    assert ind.status == "active" and ind.lag_days == 0 and ind.active


@pytest.mark.parametrize("over", [
    {"source": "yahoo"}, {"cycle": "W"}, {"agent": "crypto"}, {"status": "done"},
    {"lag_days": 121}, {"lag_days": -32}, {"lag_days": True}, {"lag_days": "3"},
    {"code": ""}, {"code": "722Y001"}, {"name": ""}, {"unit": ""}, {"id": ""}, {"unknown_field": 1},
])
def test_parse_rejects_invalid(over):
    with pytest.raises(c.CatalogError):
        c.parse(one(**over))


@pytest.mark.parametrize("lag", [-31, 0, 120])
def test_lag_boundaries_allowed(lag):
    assert c.parse(one(lag_days=lag))["X"].lag_days == lag


def test_planned_may_omit_code_and_fred_needs_no_slash():
    assert not c.parse(one(status="planned", code=""))["X"].active
    assert c.parse(one(source="fred", code="DGS2"))["X"].code == "DGS2"


def test_duplicate_id_rejected():
    data = one()
    data["indicators"].append(copy.deepcopy(BASE))
    with pytest.raises(c.CatalogError):
        c.parse(data)


@pytest.mark.parametrize("data", [None, [], {}, {"indicators": {}}])
def test_malformed_root(data):
    with pytest.raises(c.CatalogError):
        c.parse(data)
