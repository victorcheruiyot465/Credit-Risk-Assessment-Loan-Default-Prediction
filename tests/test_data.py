from src.data import make_demo_data, load_data

def test_demo_data_schema_and_target():
    df = make_demo_data(300)
    assert set(["loan_amount", "annual_income", "default"]).issubset(df.columns)
    assert set(df.default.unique()) == {0, 1}

def test_load_data():
    df = load_data()
    assert len(df) > 0
    assert df.default.isna().sum() == 0
