import numpy as np
import pandas as pd
import pytest
from forecast import forecast, IDS, COLS, PERSIST_W, prepare_history, extended_features

@pytest.fixture(scope='module')
def sample():
    t = pd.Timestamp('2024-11-30 12:00')
    h = pd.DataFrame(np.random.default_rng(42).uniform(20, 100, (336, len(IDS))), index=pd.date_range(end=t, periods=336, freq='h'), columns=IDS)
    return h, t

def test_configuration(sample):
    h,t=sample
    assert len(IDS)==468 and len(set(IDS))==468
    assert len(COLS)==58 and PERSIST_W==pytest.approx(.1)
    assert set(COLS)<=set(extended_features(prepare_history(h,t),t).columns)

def test_forecast_contract(sample):
    h,t=sample
    p=forecast(h,t)
    assert list(p.index)==IDS and np.isfinite(p).all() and (p>=0).all()

def test_future_invariance(sample):
    h,t=sample
    future=pd.DataFrame(999.,index=[t+pd.Timedelta(hours=1)],columns=IDS)
    np.testing.assert_allclose(forecast(h,t),forecast(pd.concat([h,future]),t))

def test_missing_and_short_history(sample):
    h,t=sample
    h=h.tail(48).drop(columns=IDS[0]).copy()
    h.iloc[0,0]=np.nan
    with pytest.warns(UserWarning):
        p=forecast(h,t)
    assert len(p)==468 and np.isfinite(p).all() and (p>=0).all()
