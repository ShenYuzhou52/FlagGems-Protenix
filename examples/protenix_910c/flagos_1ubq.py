"""Train one step on the local 1UBQ dataset and expose the saved weights for inference."""
import os
import sys
from pathlib import Path

from runner.flagos import initialize

initialize("train")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protenix_fixture import SingleExampleTrainer, configuration, local
from protenix_rng import seed

seed()
config = configuration()
config.base_dir = str(Path(os.environ["BENCH_OUTPUT"]) / "training")
config.checkpoint_interval = 1
trainer = SingleExampleTrainer(config)
for group in trainer.optimizer.param_groups:
    group["lr"] = 1e-5
trainer.run()
checkpoint = Path(trainer.checkpoint_dir) / "0.pt"
assert trainer.step == 1 and checkpoint.is_file()
local.parent.mkdir(parents=True, exist_ok=True)
local.symlink_to(checkpoint)
