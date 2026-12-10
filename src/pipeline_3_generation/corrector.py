r"""
================================================================================
1. PURPOSE & ROLE:
   - Module: src/pipeline_3_generation/corrector.py
   - Role: Generation-tier self-correction re-export module and interface shim.
   - Purpose: Re-exports `SelfCorrector` from `src.pipeline_5_self_correction.corrector`
     for generation-tier imports, maintaining full backwards compatibility across the
     entire TrustRAG architecture.

2. INPUT (IP):
   - Arguments passed to `SelfCorrector` and `SelfCorrector.rewrite_unverified_claims`.

3. PROCESS UNDER THE HOOD:
   - Re-exports `SelfCorrector` directly from `src.pipeline_5_self_correction.corrector`.

4. OUTPUT (OP):
   - Exported `SelfCorrector` class.

5. LIBRARIES & DEPENDENCIES:
   - src.pipeline_5_self_correction.corrector.SelfCorrector
================================================================================
"""

from src.pipeline_5_self_correction.corrector import SelfCorrector

__all__ = ["SelfCorrector"]
