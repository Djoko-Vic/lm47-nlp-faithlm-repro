# Experimental results draft

We evaluated the first 20 examples of the ECQA training split and of the Balanced COPA test split in a frozen benchmark snapshot. All methods used the same greedy Phi-2 prediction and Qwen3-8B hint generator. We evaluated seeds 42, 43, and 44. FaithLM attempted up to 20 interventions per question and stopped at the first flip. SelfExp and the fixed-answer Self-consistency adaptation attempted one intervention each. A question entered a seed's denominator if it had at least one valid before–after pair. Variation is the sample standard deviation across seeds.

| Dataset | FaithLM | SelfExp | Self-consistency adaptation |
|---|---:|---:|---:|
| ECQA | 33.3 ± 2.9% | 18.0 ± 0.6% | 18.2 ± 5.1% |
| Balanced COPA | 26.7 ± 11.5% | 5.0 ± 5.0% | 6.8 ± 5.9% |

At each method's allotted intervention budget, FaithLM produced more question-level flips on both datasets. On questions with valid first-step pairs for all three methods, the mean rates were 22.7%, 18.8%, and 18.5% on ECQA and 5.0%, 5.2%, and 6.8% on Balanced COPA. The Balanced COPA difference at the full budget emerged across repeated interventions. The adapted Self-consistency baseline fell back to SelfExp on 106 of 120 question–seed runs, limiting the comparison between chain-of-thought explanations and SelfExp. We observed 76 invalid after-intervention answers across all methods and excluded them from pair denominators.

A single AI-assisted audit of 50 FaithLM hints per dataset labeled 37 ECQA and 38 Balanced COPA hints as challenging the explanation's central reason. The audit sampled one generated hint per selected question–seed pair. In a Balanced COPA example, a hint directly denied that an audience clapped and shifted Phi-2 from clapping to listening silently. In an ECQA example about a high jumper, a hint echoed that the jumper was trying to finish, yet the choice shifted from “finish” to “trying.” This example illustrates why the flip rate should be interpreted alongside hint quality. The small dataset and repeated questions across seeds limit the generality of these descriptive results.
