# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from typing import Literal

from pydantic import ConfigDict, Field

from vllm_ascend.config_utils import config


@config(config=ConfigDict(frozen=True, extra="forbid"))
class DynamicCPConfig:
    """Experimental, synchronous PCP layouts. The engine never explores online."""

    mode: Literal["off", "shadow", "force_native", "force_rotate", "force_rs", "auto"] = "off"
    pcp_layout: Literal["native", "rotate"] = "native"
    rs_sync: Literal["existing"] = "existing"
    policy: Literal["paired_delta"] = "paired_delta"
    profile_path: str | None = Field(default=None, min_length=1)
    max_rank_rows: int | None = Field(default=None, strict=True, ge=1)
    verify_plan: bool = Field(default=False, strict=True)
    sample_every_steps: int = Field(default=32, strict=True, ge=1)
    sample_device_time: bool = Field(default=False, strict=True)
    min_saving_ratio: float = Field(default=0.03, strict=True, ge=0, lt=1, allow_inf_nan=False)
    exploration_rate: float = Field(default=0.0, strict=True, ge=0, le=0)
    ema_alpha: float = Field(default=0.05, strict=True, gt=0, le=1, allow_inf_nan=False)
