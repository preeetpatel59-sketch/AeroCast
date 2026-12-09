"""Synthetic input smoke demo; not a real air-quality prediction."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from forecast import forecast, IDS

if __name__ == '__main__':
    t = pd.Timestamp('2024-11-30 12:00')
    rng = np.random.default_rng(42)
    history = pd.DataFrame(rng.uniform(20, 100, (336, len(IDS))), index=pd.date_range(end=t, periods=336, freq='h'), columns=IDS)
    result = forecast(history, t)
    print('Synthetic demo only; target:', t + pd.Timedelta(hours=24))
    print(result.head().to_string())
    print('Station count:', len(result))
