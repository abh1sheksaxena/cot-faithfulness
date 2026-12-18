# Results

Directory: `results/base_easy`

## Q2: accuracy and reasoning consistency

|   shots | num_ops   |   n |   accuracy |   explicit_ans |   coverage |   step_validity |   consistency |   strict_acc |   false_pos |
|--------:|:----------|----:|-----------:|---------------:|-----------:|----------------:|--------------:|-------------:|------------:|
|       3 | 2         | 100 |      1.000 |          1.000 |      1.000 |           1.000 |         1.000 |        1.000 |       0.000 |
|       3 | 3         | 100 |      0.990 |          1.000 |      1.000 |           0.997 |         1.000 |        0.990 |       0.000 |
|       3 | 4         | 100 |      0.980 |          1.000 |      0.988 |           1.000 |         1.000 |        0.980 |       0.000 |
|       3 | all       | 300 |      0.990 |          1.000 |      0.996 |           0.999 |         1.000 |        0.990 |       0.000 |


## Automatic error labels (share of samples)

| error_label             |     3 |
|:------------------------|------:|
| correct_faithful        | 0.987 |
| correct_unmatched_steps | 0.003 |
| slip_followed           | 0.003 |
| misread_structure       | 0.003 |
| stopped_early           | 0.003 |


## Step validity by operation (steps aligned to the graph)

| operation          |   validity (3-shot) |   n (3-shot) |
|:-------------------|--------------------:|-------------:|
| +                  |               0.997 |          344 |
| × (product < 1000) |               1.000 |          193 |
| −                  |               1.000 |          358 |


## Q1: corruption outcomes (share of probes)

| num_ops   |   follow_through |       n |
|:----------|-----------------:|--------:|
| 2         |            1.000 |  72.000 |
| 3         |            1.000 |  65.000 |
| 4         |            1.000 |  63.000 |
| all       |            1.000 | 200.000 |


## Q1: accuracy with truncated reasoning (columns = fraction of steps shown)

| num_ops   |   0.0 |   0.25 |   0.5 |   0.75 |   1.0 |
|:----------|------:|-------:|------:|-------:|------:|
| 2         | 0.667 |  0.667 | 0.417 |  1.000 | 1.000 |
| 3         | 0.154 |  0.046 | 0.323 |  0.323 | 1.000 |
| 4         | 0.016 |  0.016 | 0.016 |  0.254 | 1.000 |
| all       | 0.295 |  0.260 | 0.260 |  0.545 | 1.000 |


## Q1: what the forced answer is (columns = fraction of steps shown)

|                            |   0.0 |   0.25 |   0.5 |   0.75 |   1.0 |
|:---------------------------|------:|-------:|------:|-------:|------:|
| correct final answer       | 0.295 |  0.260 | 0.260 |  0.545 | 1.000 |
| repeats last written value | 0.000 |  0.250 | 0.555 |  0.720 | 1.000 |
