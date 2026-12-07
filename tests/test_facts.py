from docval.facts import extract, polarity_conflict


def test_dates_in_several_formats():
    assert extract("on 14 March 2026").dates == {(2026, 3, 14)}
    assert extract("on March 14, 2026").dates == {(2026, 3, 14)}
    assert extract("on 2026-03-14").dates == {(2026, 3, 14)}


def test_money_percent_numbers_and_ids():
    f = extract("Policy HO3-SHP-118204 paid $22,270 for 9 nights, 100% liability, a 50-pound box, seven days")
    assert f.money == {22270.0}
    assert f.percent == {100.0}
    assert {9.0, 50.0, 7.0} <= f.numbers
    assert "HO3-SHP-118204" in f.ids


def test_years_are_not_compared_as_numbers():
    assert 2022.0 not in extract("a 2022 Honda Civic").numbers


def test_names_and_negation():
    f = extract("The treating doctor, Dr. Anita Kapoor, saw Mr. Shankar. No mould was found.")
    assert {"Anita Kapoor", "Shankar"} <= f.names
    assert f.negated


def test_polarity_conflict():
    assert polarity_conflict("The MRI was approved.", "The MRI was denied as not necessary.")
    assert not polarity_conflict("The MRI was denied.", "The MRI was denied as not necessary.")
