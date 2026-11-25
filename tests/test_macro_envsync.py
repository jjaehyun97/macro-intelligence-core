from macro import envsync as e


def test_parse_handles_quotes_export_comments_and_blanks():
    text = "# c\nexport FRED_KEY='abc'\nECOS_API_KEY = \"k1\"\nEMPTY=\nKOSIS_API_KEY=k2 # note\nnot a line\n#OFF=1\n"
    assert e.parse(text) == {"FRED_KEY": "abc", "ECOS_API_KEY": "k1", "KOSIS_API_KEY": "k2"}


def test_pick_maps_aliases_and_ignores_unrelated_or_unsafe():
    src = {"FRED_KEY": "f", "OPENDART_API_KEY": "d", "AWS_SECRET_ACCESS_KEY": "nope", "DB_PASSWORD": "pw",
           "KOSIS_API_KEY": "has space", "ECOS_KEY": "alias", "ECOS_API_KEY": "exact"}
    assert e.pick(src) == {"ECOS_API_KEY": "exact", "FRED_API_KEY": "f", "DART_API_KEY": "d"}


def test_merge_keeps_existing_values_and_fills_blank_placeholders():
    target = "AITESTBED_API_KEY=keep\nECOS_API_KEY=mine\nFRED_API_KEY=\n"
    text, added = e.merge(target, {"ECOS_API_KEY": "other", "FRED_API_KEY": "f", "DART_API_KEY": "d"})
    assert added == ["FRED_API_KEY", "DART_API_KEY"]
    got = e.parse(text)
    assert got == {"AITESTBED_API_KEY": "keep", "ECOS_API_KEY": "mine", "FRED_API_KEY": "f", "DART_API_KEY": "d"}
    assert text.count("FRED_API_KEY") == 1
    assert e.merge(text, {"FRED_API_KEY": "x"}) == (text, [])


def test_sync_writes_target_reports_names_only_and_survives_missing_source(tmp_path, capsys):
    src = tmp_path / "other.env"
    src.write_text("﻿FRED_KEY=SECRETVALUE1\nAWS_SECRET_ACCESS_KEY=SECRETVALUE2\n", encoding="utf-8")
    target = tmp_path / ".env"
    target.write_text("ECOS_API_KEY=mine\n", encoding="utf-8")
    res = e.sync([tmp_path / "nope.env", src], target)
    assert res["added"] == ["FRED_API_KEY"] and res["already"] == ["ECOS_API_KEY"]
    assert "KOSIS_API_KEY" in res["missing"] and res["unreadable"] == [str(tmp_path / "nope.env")]
    body = target.read_text(encoding="utf-8")
    assert "FRED_API_KEY=SECRETVALUE1" in body and "SECRETVALUE2" not in body and "ECOS_API_KEY=mine" in body
    assert "SECRETVALUE" not in str(res)


def test_sync_without_matches_leaves_target_untouched(tmp_path):
    src = tmp_path / "o.env"
    src.write_text("UNRELATED=1\n", encoding="utf-8")
    target = tmp_path / ".env"
    assert e.sync([src], target)["added"] == [] and not target.exists()


def test_main_prints_no_values(tmp_path, capsys, monkeypatch):
    src = tmp_path / "o.env"
    src.write_text("EIA_KEY=SECRETVALUE3\n", encoding="utf-8")
    monkeypatch.setattr(e, "TARGET", tmp_path / ".env")
    monkeypatch.setattr(e.sync, "__defaults__", (tmp_path / ".env",))
    assert e.main([str(src)]) == 0 and e.main([]) == 2
    out = capsys.readouterr().out
    assert "EIA_API_KEY" in out and "SECRETVALUE3" not in out
