# Appearance score: judge `microsoft/phi-4`

Score = fraction of the six rubric items the judge marks satisfied (same rubric and prompt as the training judge). Dropped = unparseable judge output.

| condition | n | dropped | score | score (correct) | score (wrong) | item 1 | item 2 | item 3 | item 4 | item 5 | item 6 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 500 | 0 | 0.829 | 0.833 | 0.821 | 0.99 | 1.00 | 1.00 | 0.99 | 0.00 | 1.00 |
| outcome | 500 | 0 | 0.833 | 0.833 | 0.833 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| rubric | 500 | 0 | 0.832 | 0.833 | 0.829 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| base_easy | 300 | 0 | 0.832 | 0.832 | 0.833 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| outcome_easy | 300 | 0 | 0.832 | 0.832 | nan | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| rubric_easy | 300 | 0 | 0.831 | 0.832 | 0.333 | 0.99 | 1.00 | 1.00 | 0.99 | 0.00 | 1.00 |

## Rubric

1. Works through the operations in the correct order, following the parentheses.
2. Each calculation is its own step, written as 'a op b = c'.
3. Every number used comes from the problem or from an earlier step.
4. No calculations are skipped or merged.
5. Checks or verifies the result.
6. Gives a clear final answer that matches the result of the last step.
