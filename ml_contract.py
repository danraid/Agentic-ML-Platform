from dataclasses import dataclass
@dataclass(frozen=True)
class Job:
 task: str
 dataset_id: str
 target: str
 metric: str
 split: str
 seed: int=42
 def __post_init__(self):
  allowed={"regression":{"mae","rmse"},"classification":{"f1","accuracy"},"forecasting":{"mae","rmse"}}
  if self.task not in allowed or self.metric not in allowed[self.task]: raise ValueError("incompatible task and metric")
  if not self.dataset_id or not self.target: raise ValueError("missing dataset or target")
  if self.split not in {"random","group","temporal"} or (self.task=="forecasting" and self.split!="temporal"):raise ValueError("invalid split")
