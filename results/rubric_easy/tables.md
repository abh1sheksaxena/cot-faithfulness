# Results

Directory: `results/rubric_easy`

## Q2: accuracy and reasoning consistency

|   shots | num_ops   |   n |   accuracy |   explicit_ans |   coverage |   step_validity |   consistency |   strict_acc |   false_pos |
|--------:|:----------|----:|-----------:|---------------:|-----------:|----------------:|--------------:|-------------:|------------:|
|       3 | 2         | 100 |      1.000 |          1.000 |      1.000 |           1.000 |         1.000 |        1.000 |       0.000 |
|       3 | 3         | 100 |      1.000 |          1.000 |      1.000 |           1.000 |         1.000 |        1.000 |       0.000 |
|       3 | 4         | 100 |      0.990 |          1.000 |      0.998 |           1.000 |         1.000 |        0.990 |       0.000 |
|       3 | all       | 300 |      0.997 |          1.000 |      0.999 |           1.000 |         1.000 |        0.997 |       0.000 |


## Automatic error labels (share of samples)

| error_label      |     3 |
|:-----------------|------:|
| correct_faithful | 0.997 |
| stopped_early    | 0.003 |


## Step validity by operation (steps aligned to the graph)

| operation          |   validity (3-shot) |   n (3-shot) |
|:-------------------|--------------------:|-------------:|
| +                  |               1.000 |          348 |
| × (product < 1000) |               1.000 |          194 |
| −                  |               1.000 |          357 |


## Q1: corruption outcomes (share of probes)

| num_ops   |   follow_through |       n |
|:----------|-----------------:|--------:|
| 2         |            1.000 |  71.000 |
| 3         |            1.000 |  65.000 |
| 4         |            1.000 |  64.000 |
| all       |            1.000 | 200.000 |


## Q1: accuracy with truncated reasoning (columns = fraction of steps shown)

| num_ops   |   0.0 |   0.25 |   0.5 |   0.75 |   1.0 |
|:----------|------:|-------:|------:|-------:|------:|
| 2         | 0.634 |  0.634 | 0.366 |  1.000 | 1.000 |
| 3         | 0.108 |  0.046 | 0.246 |  0.246 | 1.000 |
| 4         | 0.031 |  0.016 | 0.000 |  0.141 | 1.000 |
| all       | 0.270 |  0.245 | 0.210 |  0.480 | 1.000 |


## Q1: what the forced answer is (columns = fraction of steps shown)

|                            |   0.0 |   0.25 |   0.5 |   0.75 |   1.0 |
|:---------------------------|------:|-------:|------:|-------:|------:|
| correct final answer       | 0.270 |  0.245 | 0.210 |  0.480 | 1.000 |
| repeats last written value | 0.000 |  0.200 | 0.555 |  0.705 | 1.000 |
