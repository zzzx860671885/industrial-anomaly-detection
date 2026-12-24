
## per defect type (mean over seeds)


### bottle ratio=10%

| method | defect | n | image_auroc | recall | pixel_auroc | dice |
|---|---|---|---|---|---|---|
| Conv-AE | broken_large | 20 | 1.0000 | 1.0000 | 0.4403 | 0.2975 |
| Conv-AE | broken_small | 22 | 0.9985 | 1.0000 | 0.7447 | 0.4658 |
| Conv-AE | contamination | 21 | 0.9627 | 0.9524 | 0.8087 | 0.4773 |
| PaDiM | broken_large | 20 | 0.9992 | 1.0000 | 0.9873 | 0.7439 |
| PaDiM | broken_small | 22 | 0.9992 | 1.0000 | 0.9963 | 0.6115 |
| PaDiM | contamination | 21 | 0.9952 | 1.0000 | 0.9785 | 0.5891 |
| PatchCore | broken_large | 20 | 1.0000 | 1.0000 | 0.9878 | 0.6594 |
| PatchCore | broken_small | 22 | 1.0000 | 1.0000 | 0.9958 | 0.4995 |
| PatchCore | contamination | 21 | 0.9992 | 1.0000 | 0.9783 | 0.5933 |

### bottle ratio=100%

| method | defect | n | image_auroc | recall | pixel_auroc | dice |
|---|---|---|---|---|---|---|
| Conv-AE | broken_large | 20 | 1.0000 | 1.0000 | 0.3997 | 0.3075 |
| Conv-AE | broken_small | 22 | 0.9985 | 1.0000 | 0.7343 | 0.4934 |
| Conv-AE | contamination | 21 | 0.9492 | 0.9524 | 0.9165 | 0.5780 |
| PaDiM | broken_large | 20 | 1.0000 | 1.0000 | 0.9867 | 0.6763 |
| PaDiM | broken_small | 22 | 1.0000 | 1.0000 | 0.9958 | 0.5353 |
| PaDiM | contamination | 21 | 1.0000 | 1.0000 | 0.9832 | 0.6082 |
| PatchCore | broken_large | 20 | 1.0000 | 1.0000 | 0.9890 | 0.5949 |
| PatchCore | broken_small | 22 | 1.0000 | 1.0000 | 0.9961 | 0.4270 |
| PatchCore | contamination | 21 | 1.0000 | 1.0000 | 0.9839 | 0.5583 |

### capsule ratio=10%

| method | defect | n | image_auroc | recall | pixel_auroc | dice |
|---|---|---|---|---|---|---|
| Conv-AE | crack | 23 | 0.6427 | 0.4348 | 0.8629 | 0.2087 |
| Conv-AE | faulty_imprint | 22 | 0.5119 | 0.2121 | 0.0539 | 0.0000 |
| Conv-AE | poke | 21 | 0.5604 | 0.2381 | 0.6542 | 0.1560 |
| Conv-AE | scratch | 23 | 0.5854 | 0.2464 | 0.4641 | 0.0022 |
| Conv-AE | squeeze | 20 | 0.8812 | 0.9667 | 0.6560 | 0.1900 |
| PaDiM | crack | 23 | 0.8670 | 0.2464 | 0.9944 | 0.3231 |
| PaDiM | faulty_imprint | 22 | 0.7497 | 0.1212 | 0.9943 | 0.1002 |
| PaDiM | poke | 21 | 0.7930 | 0.0635 | 0.9948 | 0.3061 |
| PaDiM | scratch | 23 | 0.8084 | 0.1014 | 0.9696 | 0.0769 |
| PaDiM | squeeze | 20 | 0.9565 | 0.4667 | 0.9781 | 0.3741 |
| PatchCore | crack | 23 | 0.9074 | 0.3623 | 0.9844 | 0.2972 |
| PatchCore | faulty_imprint | 22 | 0.8070 | 0.1061 | 0.9941 | 0.1062 |
| PatchCore | poke | 21 | 0.8916 | 0.1905 | 0.9933 | 0.2037 |
| PatchCore | scratch | 23 | 0.7965 | 0.0435 | 0.9096 | 0.0696 |
| PatchCore | squeeze | 20 | 0.9833 | 0.5000 | 0.9710 | 0.3692 |

### capsule ratio=100%

| method | defect | n | image_auroc | recall | pixel_auroc | dice |
|---|---|---|---|---|---|---|
| Conv-AE | crack | 23 | 0.7360 | 0.7971 | 0.9404 | 0.2864 |
| Conv-AE | faulty_imprint | 22 | 0.4921 | 0.4394 | 0.2307 | 0.0000 |
| Conv-AE | poke | 21 | 0.5700 | 0.6032 | 0.8529 | 0.2324 |
| Conv-AE | scratch | 23 | 0.6030 | 0.6232 | 0.6296 | 0.0113 |
| Conv-AE | squeeze | 20 | 0.9486 | 1.0000 | 0.7781 | 0.2310 |
| PaDiM | crack | 23 | 0.9603 | 0.6087 | 0.9959 | 0.2944 |
| PaDiM | faulty_imprint | 22 | 0.8814 | 0.0909 | 0.9972 | 0.3536 |
| PaDiM | poke | 21 | 0.9027 | 0.1429 | 0.9965 | 0.3681 |
| PaDiM | scratch | 23 | 0.9074 | 0.1304 | 0.9777 | 0.2298 |
| PaDiM | squeeze | 20 | 0.9957 | 0.9500 | 0.9820 | 0.4552 |
| PatchCore | crack | 23 | 0.9452 | 0.5797 | 0.9945 | 0.2630 |
| PatchCore | faulty_imprint | 22 | 0.9328 | 0.1667 | 0.9987 | 0.4495 |
| PatchCore | poke | 21 | 0.9662 | 0.3333 | 0.9970 | 0.2802 |
| PatchCore | scratch | 23 | 0.9124 | 0.0580 | 0.9788 | 0.2622 |
| PatchCore | squeeze | 20 | 0.9993 | 0.9000 | 0.9857 | 0.5007 |

### screw ratio=10%

| method | defect | n | image_auroc | recall | pixel_auroc | dice |
|---|---|---|---|---|---|---|
| Conv-AE | manipulated_front | 24 | 0.4980 | 0.9583 | 0.9541 | 0.2133 |
| Conv-AE | scratch_head | 24 | 0.4685 | 0.9861 | 0.9135 | 0.0319 |
| Conv-AE | scratch_neck | 25 | 0.3844 | 0.9600 | 0.8157 | 0.0320 |
| Conv-AE | thread_side | 23 | 0.4256 | 0.7971 | 0.8108 | 0.0076 |
| Conv-AE | thread_top | 23 | 0.5090 | 0.9275 | 0.7940 | 0.0337 |
| PaDiM | manipulated_front | 24 | 0.5955 | 0.0694 | 0.9661 | 0.0495 |
| PaDiM | scratch_head | 24 | 0.5623 | 0.0000 | 0.9624 | 0.0000 |
| PaDiM | scratch_neck | 25 | 0.6036 | 0.0533 | 0.9662 | 0.0158 |
| PaDiM | thread_side | 23 | 0.4875 | 0.0000 | 0.9231 | 0.0000 |
| PaDiM | thread_top | 23 | 0.6105 | 0.0725 | 0.9411 | 0.0000 |
| PatchCore | manipulated_front | 24 | 0.6165 | 0.0694 | 0.8062 | 0.0085 |
| PatchCore | scratch_head | 24 | 0.7154 | 0.0278 | 0.9416 | 0.0643 |
| PatchCore | scratch_neck | 25 | 0.7561 | 0.1067 | 0.9701 | 0.1353 |
| PatchCore | thread_side | 23 | 0.5511 | 0.0290 | 0.6994 | 0.0011 |
| PatchCore | thread_top | 23 | 0.7101 | 0.0870 | 0.9134 | 0.0437 |

### screw ratio=100%

| method | defect | n | image_auroc | recall | pixel_auroc | dice |
|---|---|---|---|---|---|---|
| Conv-AE | manipulated_front | 24 | 0.5959 | 0.8472 | 0.9437 | 0.2060 |
| Conv-AE | scratch_head | 24 | 0.5969 | 0.8611 | 0.9263 | 0.0449 |
| Conv-AE | scratch_neck | 25 | 0.5249 | 0.8800 | 0.9215 | 0.0873 |
| Conv-AE | thread_side | 23 | 0.5041 | 0.7681 | 0.8843 | 0.0136 |
| Conv-AE | thread_top | 23 | 0.6483 | 0.9275 | 0.9228 | 0.1137 |
| PaDiM | manipulated_front | 24 | 0.8902 | 0.4167 | 0.9877 | 0.3152 |
| PaDiM | scratch_head | 24 | 0.7581 | 0.2083 | 0.9906 | 0.2145 |
| PaDiM | scratch_neck | 25 | 0.7512 | 0.2800 | 0.9941 | 0.4184 |
| PaDiM | thread_side | 23 | 0.6469 | 0.1739 | 0.9525 | 0.0241 |
| PaDiM | thread_top | 23 | 0.7667 | 0.2174 | 0.9771 | 0.0941 |
| PatchCore | manipulated_front | 24 | 0.7121 | 0.2083 | 0.9777 | 0.1533 |
| PatchCore | scratch_head | 24 | 0.9153 | 0.6111 | 0.9960 | 0.3110 |
| PatchCore | scratch_neck | 25 | 0.9080 | 0.6800 | 0.9974 | 0.3910 |
| PatchCore | thread_side | 23 | 0.6709 | 0.1884 | 0.9543 | 0.0265 |
| PatchCore | thread_top | 23 | 0.9180 | 0.5797 | 0.9905 | 0.3169 |