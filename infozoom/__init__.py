# -*- coding: utf-8 -*-
"""InfoZoom: information-gain guided zoom-in post-training for MLLMs.

Modules:

* ``adapter``, ``input_spec`` -- model loading, chat inputs, teacher-forced
  log-probabilities and generation (Qwen4 is the target model)
* ``info_gain``  -- crop information gain (Delta-SI) and closed-set dH
* ``info_gain_analysis`` -- validation of Delta-SI before it is a reward
* ``protocol``  -- action format (``<zoom>`` / ``<answer>``) and turn texts
* ``tasks``     -- answer types (country, multiple choice, open): prompts and judges
* ``benchmarks`` -- V*Bench / HR-Bench / InfographicVQA converters and metrics
* ``train_data`` -- training sets beyond geolocation (Visual-CoT) and geolocation as task JSONL
* ``data``      -- samples (GT CSV or task JSONL), cluster splits, held-out guards
* ``env``       -- multi-turn zoom episodes (rollouts)
* ``rewards``   -- accuracy + clipped marginal Delta-SI - visual-token cost
* ``sft_data``  -- cold-start trajectories from ``info-gain`` rows
* ``grpo``      -- group advantages, clipped policy loss, SFT and GRPO loops
* ``policy``    -- Hugging Face policy with LoRA on top of ``ModelAdapter``
* ``router``    -- information-density token router and Delta-SI pseudo-labels
* ``compress``  -- router-guided visual token merging inside the model forward
* ``gate``      -- uncertainty gate (answer directly when confident)
* ``distill``   -- router inverse distillation and token-budget evaluation
* ``geography``, ``grouping``, ``stats``, ``provenance``, ``gpu`` -- shared
  utilities

Run ``python -m infozoom --help``.
"""
