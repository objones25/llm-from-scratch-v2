"""obslog -- drop-in observability plumbing for Python applications and ML runs.

    from packedlm.obslog.setup import configure
    from packedlm.obslog.context import log_context, new_request_id
    from packedlm.obslog.wandb_run import start_run, log_checkpoint

Nothing here imports wandb at module load, so the logging half works in a
project that has never heard of W&B.
"""

__all__ = ["context", "json_formatter", "redact", "setup", "wandb_run"]  # pyright: ignore[reportUnsupportedDunderAll]  # submodules, imported on demand by `from packedlm.obslog import *`
