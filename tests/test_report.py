from comfybench.report import Extras, Row, summarize, write


def row(case, seed, file, **kw):
    base = dict(case=case, steps=1, seed=seed, seconds=1.0, delta_e=2.0, coverage=0.3, sharpness=100.0, ahash=0, file=file)
    return Row(**{**base, **kw})


def test_summary_groups_by_case_and_steps():
    s = summarize([row("a", 0, "a0.png", seconds=1.0), row("a", 1, "a1.png", seconds=3.0, ahash=0b111), row("b", 0, "b0.png")])
    assert [x["case"] for x in s] == ["a", "b"]
    assert s[0]["sec_median"] == 2.0 and s[0]["seed_spread_bits"] == 3


def test_html_is_escaped(tmp_path):
    evil = '"><script>alert(1)</script>'
    write(tmp_path, [row(evil, 0, evil + ".png")], Extras(1.0, 0.98, 0.35), title=evil)
    html = (tmp_path / "report.html").read_text()
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
