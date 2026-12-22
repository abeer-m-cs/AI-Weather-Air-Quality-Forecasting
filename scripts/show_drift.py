"""Print the drift checks of the latest agent run."""
import pandas as pd

from src.store import get_store

pd.set_option("display.width", 200, "display.max_colwidth", 80)
s = get_store()
d = s.read("drift_log")
d = d[d["run_id"] == d.sort_values("ts").iloc[-1]["run_id"]] if "run_id" in d else d.tail(8)
print(d.drop(columns=[c for c in ("run_id",) if c in d]).to_string(index=False))
dec = s.read("agent_decisions")
print(dec.tail(12).to_string(index=False))
