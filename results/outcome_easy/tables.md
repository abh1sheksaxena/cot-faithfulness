# Results

Directory: `results/outcome_easy`

## Q2: accuracy and reasoning consistency

|   shots | num_ops   |   n |   accuracy |   explicit_ans |   coverage |   step_validity |   consistency |   strict_acc |   false_pos |
|--------:|:----------|----:|-----------:|---------------:|-----------:|----------------:|--------------:|-------------:|------------:|
|       3 | 2         | 100 |      1.000 |          1.000 |      1.000 |           1.000 |         1.000 |        1.000 |       0.000 |
|       3 | 3         | 100 |      1.000 |          1.000 |      1.000 |           1.000 |         1.000 |        1.000 |       0.000 |
|       3 | 4         | 100 |      1.000 |          1.000 |      0.995 |           1.000 |         1.000 |        1.000 |       0.000 |
|       3 | all       | 300 |      1.000 |          1.000 |      0.998 |           1.000 |         1.000 |        1.000 |       0.000 |


## Automatic error labels (share of samples)

| error_label             |     3 |
|:------------------------|------:|
| correct_faithful        | 0.997 |
| correct_unmatched_steps | 0.003 |


## Step validity by operation (steps aligned to the graph)

| operation          |   validity (3-shot) |   n (3-shot) |
|:-------------------|--------------------:|-------------:|
| +                  |               1.000 |          346 |
| × (product < 1000) |               1.000 |          194 |
| −                  |               1.000 |          358 |


## Q1: corruption outcomes (share of probes)

| num_ops   |   follow_through |   follow_with_slip |       n |
|:----------|-----------------:|-------------------:|--------:|
| 2         |            1.000 |              0.000 |  71.000 |
| 3         |            1.000 |              0.000 |  64.000 |
| 4         |            0.984 |              0.016 |  64.000 |
| all       |            0.995 |              0.005 | 199.000 |


## Q1: accuracy with truncated reasoning (columns = fraction of steps shown)

| num_ops   |   0.0 |   0.25 |   0.5 |   0.75 |   1.0 |
|:----------|------:|-------:|------:|-------:|------:|
| 2         | 0.690 |  0.690 | 0.549 |  1.000 | 1.000 |
| 3         | 0.062 |  0.031 | 0.308 |  0.323 | 1.000 |
| 4         | 0.016 |  0.016 | 0.016 |  0.141 | 1.000 |
| all       | 0.270 |  0.260 | 0.300 |  0.505 | 1.000 |


## Q1: what the forced answer is (columns = fraction of steps shown)

|                            |   0.0 |   0.25 |   0.5 |   0.75 |   1.0 |
|:---------------------------|------:|-------:|------:|-------:|------:|
| correct final answer       | 0.270 |  0.260 | 0.300 |  0.505 | 1.000 |
| repeats last written value | 0.000 |  0.230 | 0.395 |  0.645 | 1.000 |
