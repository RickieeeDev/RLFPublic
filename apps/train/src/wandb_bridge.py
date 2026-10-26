"""Weights & Biases bridge for rlf's train app.

train.exe starts this script and writes one JSON object per line to its stdin:
  {"init": {...}}   first line: project, entity, name, group, tags, id, dir, config
  {"log": {...}}    one per iteration: metric name -> number
  {"finish": true}  last line: upload what is left and close the run
Everything printed here goes to wandb_bridge.log in the checkpoint folder.
"""

import json
import sys


def main():
    import wandb

    run = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        if "init" in msg:
            a = msg["init"]
            run = wandb.init(
                project=a["project"],
                entity=a.get("entity") or None,
                name=a.get("name") or None,
                group=a.get("group") or None,
                tags=a.get("tags") or None,
                id=a["id"],
                resume="allow",
                dir=a["dir"],
                config=a["config"],
            )
            # Curves over environment steps (also continues correctly after a resume)
            run.define_metric("total_steps")
            run.define_metric("*", step_metric="total_steps")
            print(f"wandb run: {run.url}", flush=True)
        elif "log" in msg and run is not None:
            run.log(msg["log"])
        elif "finish" in msg:
            break
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
