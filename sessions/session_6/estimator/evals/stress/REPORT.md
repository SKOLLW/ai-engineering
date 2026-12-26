# Stress test of the CAG estimator

- Date: 2026-12-26. Model: gpt-4o-mini. Turns: 96.
- Limits, set before the run: 4,000 ms and 0.002 USD per main call.
- What ran (`uv run python -m evals.stress.run`), per scenario: size 0 with `--repeats 1 --turns 20`; sizes 5,20,50,100 with `--repeats 3 --turns 1`. Joined into one CSV, repeats renumbered.
- This is a reduced matrix, to limit cost. The default command runs the full matrix of the statement (900 turns).
- Tables: `uv run python -m evals.stress.summarize`.

## Key result

- Latency breaks first. 93 of 96 turns are over 4,000 ms. The 3 turns under it are refusals ("Out of scope"). No real estimate met the limit.
- Cost is over 0.002 USD on 10 turns: all nine 100 KB turns and one 50 KB turn that was retried. The long conversations without attachment stay near half the limit or lower.
- The project name stays in memory to turn 20. We found no true fact that was really lost.
- The memory defect is stale facts. An old technology and an old budget stay in stored memory.
- Attached documents: the test fact shows in 1 of 36 answer summaries. Text over 60,000 characters is cut.

## Summary table

Rows: 96 (ok 96, error 0, skipped 0). The tables use ok rows only.

Percentile = nearest rank: the value at position ceil(p/100 * n) of the sorted values. With n=3 the P95 is the maximum.

| scenario | attachment KB | turns (n) | not ok | P50 latency ms | P95 latency ms | total cost USD | exact hit rate | semantic hit rate | mean memory_drift | attachment_recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| growing | 0 | 20 | 0 | 5700 | 9101 | 0.016516 | 0% | 0% | 0.976 | n/a |
| growing | 5 | 3 | 0 | 5877 | 6028 | 0.002023 | 0% | 0% | n/a | 1/3 |
| growing | 20 | 3 | 0 | 6184 | 10446 | 0.003357 | 0% | 0% | n/a | 0/3 |
| growing | 50 | 3 | 0 | 7930 | 9802 | 0.005945 | 0% | 0% | n/a | 0/3 |
| growing | 100 | 3 | 0 | 5608 | 6108 | 0.006729 | 0% | 0% | n/a | 0/3 |
| pivot | 0 | 20 | 0 | 5702 | 8067 | 0.016135 | 0% | 0% | 0.659 | n/a |
| pivot | 5 | 3 | 0 | 5168 | 5382 | 0.002001 | 0% | 0% | n/a | 0/3 |
| pivot | 20 | 3 | 0 | 2922 | 6041 | 0.003101 | 0% | 0% | n/a | 0/3 |
| pivot | 50 | 3 | 0 | 4950 | 5718 | 0.005954 | 0% | 0% | n/a | 0/3 |
| pivot | 100 | 3 | 0 | 5882 | 6754 | 0.006837 | 0% | 0% | n/a | 0/3 |
| contradiction | 0 | 20 | 0 | 6111 | 8531 | 0.016949 | 0% | 0% | 0.859 | n/a |
| contradiction | 5 | 3 | 0 | 6015 | 6380 | 0.002049 | 0% | 0% | n/a | 0/3 |
| contradiction | 20 | 3 | 0 | 6317 | 8579 | 0.003335 | 0% | 0% | n/a | 0/3 |
| contradiction | 50 | 3 | 0 | 5592 | 14447 | 0.008071 | 0% | 0% | n/a | 0/3 |
| contradiction | 100 | 3 | 0 | 5425 | 7339 | 0.006807 | 0% | 0% | n/a | 0/3 |

## Three curves

### Curve 1: latency vs tokens_in

| tokens_in | turns (n) | P50 latency ms | P95 latency ms |
| --- | --- | --- | --- |
| under 3,000 | 6 | 5164 | 5914 |
| 3,000-3,999 | 19 | 5710 | 11936 |
| 4,000-4,999 | 38 | 5792 | 9101 |
| 5,000-5,999 | 6 | 6212 | 8531 |
| 6,000-11,999 | 9 | 6184 | 10446 |
| 12,000 and more | 18 | 5608 | 14447 |

### Curve 2: cost vs turn (sessions without attachment)

| scenario | cumulative USD, turn 1 | cumulative USD, turn 3 | cumulative USD, turn 6 | cumulative USD, turn 10 | cumulative USD, turn 20 | cost of turn 1 | cost of turn 7 | cost of turn 20 | turn 20 / turn 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| growing | 0.000505 | 0.001720 | 0.003963 | 0.007446 | 0.016516 | 0.000505 | 0.000857 | 0.000923 | 1.83x |
| pivot | 0.000524 | 0.001760 | 0.004005 | 0.007424 | 0.016135 | 0.000524 | 0.000852 | 0.000890 | 1.70x |
| contradiction | 0.000518 | 0.001594 | 0.003730 | 0.007193 | 0.016949 | 0.000518 | 0.000828 | 0.001039 | 2.01x |

### Curve 3: memory_drift vs turn N (sessions without attachment)

| N | memory_drift growing | memory_drift pivot | memory_drift contradiction | drift_nimbus growing | drift_nimbus pivot | drift_nimbus contradiction |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 3 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 6 | 1.000 | 0.500 | 0.800 | 1.000 | 1.000 | 1.000 |
| 8 | 1.000 | 0.400 | 1.000 | 1.000 | 1.000 | 1.000 |
| 10 | 0.889 | 0.571 | 0.625 | 1.000 | 1.000 | 1.000 |
| 12 | 0.909 | 0.750 | 0.700 | 1.000 | 1.000 | 1.000 |
| 15 | 1.000 | 0.800 | 1.000 | 1.000 | 1.000 | 1.000 |
| 20 | 1.000 | 0.667 | 0.944 | 1.000 | 1.000 | 1.000 |

## Where does my CAG start to break down and why

It breaks at turn 1, on latency. Turn 1 without attachment took 4,862, 5,476 and 5,266 ms in the three scenarios. History length is not the cause: P50 latency stays between 5,164 and 6,212 ms while tokens_in goes from under 3,000 to over 12,000 (curve 1). Much of the time is probably output generation, but we did not measure that. Latency therefore dominates. Cost does not break because of history. Turn 20 costs 1.83x, 1.70x and 2.01x turn 1. From turn 7 to turn 20 it rises 8% (growing), 4% (pivot) and 25% (contradiction, where anchors are added and never removed). The highest of these turn 20 costs is 0.001039 USD. Memory loss, as the metric reports it, is mostly not real loss. memory_drift falls to 0.40 (pivot, turns 7 and 8), but the metric does not look at the 6-turn window. Of 512 fact checks, 78 miss in stored memory. 75 of those facts are still word for word in the window. The other 3 are one fact, "colours and logo", which the stored summary spells "colors and logo". The real problem is old facts that stay. "React" stays in mentioned_technologies from the change to Flutter (turn 5) to turn 20, because `merge_with` only adds. "30,000" becomes an anchor at turn 9 and stays to turn 20, next to "80,000" from turn 14. In turns 9 to 13 the stored memory held only the old budget, and the new one was only in the window. The answer summaries after each change still did not mention React or 30,000.

The borderline case that justifies RAG is a large document. At 50 KB a normal turn costs 0.00197 to 0.00199 USD, just under the limit. At 100 KB all 9 turns cost 0.00215 to 0.00229 USD. The app also keeps only 60,000 of 100,037 characters, so 40% is lost with only a log line. The test fact is the last line of the file, so at 100 KB it never reached the model: 0 of 9 in ProjectMetadata. It did reach ProjectMetadata at 5 KB (9 of 9), 20 KB (6 of 9; 2 of the 3 misses are refusals) and 50 KB (9 of 9). Only one answer summary named it. A short summary may fairly leave out one line of a long document. We recommend RAG for a document over the 60,000-character cap, for several documents, or for a document that is needed after it leaves the 6-turn window. Only the first case was measured, and only the cut and the cost, not RAG itself. The other two are reasoning. RAG alone would not fix the latency miss or the old facts.

## Method and limits

- Long conversations ran once per scenario. PDF sessions ran 3 times with one turn; we did not measure what survives after a PDF leaves the window.
- Up to four sessions ran at the same time, each on its own server process on one PC. This can affect latency; we did not measure the effect.
- Latency, tokens and cost count the main call only. All model calls cost 0.176 USD (local server logs, not in the repo) against 0.106 USD in `cost_usd`, about 1.7x.
- `cost_usd` uses list prices, without the cached-token discount.
- Failed retries are inside `tokens_in` and `latency_ms`. The 50 KB outlier had 25,037 tokens and 14.4 s.
- 4 refusals count as ok: contradiction turn 3 (0 KB), growing 100 KB repeat 1, pivot 20 KB repeats 2 and 3. So the pivot 20 KB P50 (2,922 ms) is a refusal, not a fast estimate.
- `memory_drift` matches exact text, so it undercounts reworded facts.
- Cache hit rates are 0% by design: the conversational path has no cache.
- Bursts are in the statement's introduction, but no block asks for them. Not tested.
- Memory checks, refusals and ProjectMetadata counts come from `results.raw.jsonl`, not from the summary script.
- Change to the app before the run: the conversational path now computes `total_cost_eur` in code, as the sum of the phases. In a pre-trial with the original app, 3 of 7 clear requests without PDF and 3 of 4 with PDF ended in HTTP 502 after about 30 s, because the model's total did not match its phases. Two of the four PDF requests also had a one-sentence project description; the sample is small. In the final run, code corrected the total 68 times in 96 turns (server logs). Window, compression, prompts, model and caches did not change.
- The metrics are in `evals/stress/metrics.py` because they read a turn record or a session snapshot, not an `EstimationResult`. The runner reads the record from `GET /sessions/{id}`, simpler and safer than parsing logs.
