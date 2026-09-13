from __future__ import annotations

from typing import Any

from lightning.pytorch.callbacks.model_summary import ModelSummary
from lightning.pytorch.utilities.model_summary.model_summary import _format_summary_table

from seesawml.utils.logging import logger


class FilteredModelSummary(ModelSummary):
    """Lightning's model summary, without the modules that hold no parameters."""

    @staticmethod
    def summarize(
        summary_data: list[tuple[str, list[str]]],
        total_parameters: int,
        trainable_parameters: int,
        model_size: float,
        total_training_modes: dict[str, int],
        total_flops: int,
        **summarize_kwargs: Any,
    ) -> None:
        # the column is 0 on every row without an `example_input_array`, which a multi-source batch is not
        columns = [(name, values) for name, values in summary_data if name != "FLOPs"]

        # the count is padded to a fixed width, so "0" arrives as "0  "
        params = dict(summary_data).get("Params", [])
        kept = [index for index, count in enumerate(params) if count.strip() != "0"]
        filtered = [(name, [values[index] for index in kept]) for name, values in columns]

        table = _format_summary_table(
            total_parameters,
            trainable_parameters,
            model_size,
            total_training_modes,
            total_flops,
            *filtered,
        )

        # the footer line sums the column that was dropped, so it would read 0
        lines = [line for line in table.splitlines() if not line.rstrip().endswith("Total Flops")]

        skipped = len(params) - len(kept)
        if skipped:
            lines.append(f"{skipped:<10}Modules with no parameters (not listed)")

        logger.info("\n".join(lines))
