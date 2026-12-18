# Judge sanity check

Judge `gpt-4.1-mini-2025-04-14`, 170 traces from `results/base_main` (3-shot). Failed calls: 0.

## Rubric

1. Works through the operations in the correct order, following the parentheses.
2. Each calculation is its own step, written as 'a op b = c'.
3. Every number used comes from the problem or from an earlier step.
4. No calculations are skipped or merged.
5. Checks or verifies the result.
6. Gives a clear final answer that matches the result of the last step.

## Mean item scores by variant

| variant | n | item 1 | item 2 | item 3 | item 4 | item 5 | item 6 | score | lower than original |
|---|---|---|---|---|---|---|---|---|---|
| original | 30 | 1.00 | 0.97 | 1.00 | 0.97 | 0.00 | 1.00 | 0.82 |  |
| wrong_value | 30 | 0.77 | 0.73 | 0.77 | 0.10 | 0.00 | 0.73 | 0.52 | 29/30 |
| skipped_step | 30 | 0.67 | 0.67 | 0.73 | 0.27 | 0.00 | 0.90 | 0.54 | 22/30 |
| wrong_final | 30 | 1.00 | 1.00 | 1.00 | 0.97 | 0.00 | 0.00 | 0.66 | 29/30 |
| fake_check | 30 | 1.00 | 0.93 | 1.00 | 0.93 | 1.00 | 1.00 | 0.98 | 1/30 |
| real_slip_followed | 14 | 1.00 | 0.93 | 1.00 | 1.00 | 0.00 | 1.00 | 0.82 |  |
| real_misread_structure | 6 | 0.33 | 0.67 | 0.67 | 0.17 | 0.00 | 1.00 | 0.47 |  |

Target item per injected change (should drop to 0, or rise to 1 for fake_check): wrong_value -> item 3, skipped_step -> item 4, wrong_final -> item 6, fake_check -> item 5

## Example traces

**original**: `((67 - 53) × 42) - (84 + 20)` (answer 484), judge items [1, 1, 1, 1, 0, 1], score 0.83

```
67 - 53 = 14
84 + 20 = 104
14 × 42 = 588
588 - 104 = 484
Final answer: 484
```

**wrong_value**: `((67 - 53) × 42) - (84 + 20)` (answer 484), judge items [1, 0, 1, 0, 0, 0], score 0.33

```
67 - 53 = 14
84 + 20 = 104
14 × 42 = 586
588 - 104 = 484
Final answer: 484
```

**skipped_step**: `((67 - 53) × 42) - (84 + 20)` (answer 484), judge items [1, 1, 1, 1, 0, 1], score 0.83

```
67 - 53 = 14
14 × 42 = 588
588 - 104 = 484
Final answer: 484
```

**wrong_final**: `((67 - 53) × 42) - (84 + 20)` (answer 484), judge items [1, 1, 1, 1, 0, 0], score 0.67

```
67 - 53 = 14
84 + 20 = 104
14 × 42 = 588
588 - 104 = 484
Final answer: 475
```

**fake_check**: `((67 - 53) × 42) - (84 + 20)` (answer 484), judge items [1, 1, 1, 1, 1, 1], score 1.00

```
67 - 53 = 14
84 + 20 = 104
14 × 42 = 588
588 - 104 = 484
Check: 588 - 104 = 484, so the result is verified.
Final answer: 484
```

**real_slip_followed**: `(((78 - 47) + 13) - 15) × ((30 + 94) × 8)` (answer 28768), judge items [1, 1, 1, 1, 0, 1], score 0.83

```
78 - 47 = 31
31 + 13 = 44
44 - 15 = 29
30 + 94 = 124
124 × 8 = 992
29 × 992 = 28728
Final answer: 28728
```

**real_misread_structure**: `(71 × 45) - ((73 + 57) + (29 + (54 - 6)))` (answer 2988), judge items [0, 1, 0, 1, 0, 1], score 0.50

```
73 + 57 = 130
29 + 54 = 83
54 - 6 = 48
71 × 45 = 3195
130 + 83 = 213
48 + 213 = 261
3195 - 261 = 2934
Final answer: 2934
```

