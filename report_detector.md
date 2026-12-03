# Explanation-consistency detection: results

Negatives: clean + same-budget noise images; positives: attacked images (whether or not they fooled the model). TPR at 5 % FPR: threshold from half of the subjects' benign images, applied to the other half. AUROC in brackets: 95 % subject-bootstrap interval. No detector is fitted to attacked images.

## Attack outcomes

| model | attack | level | n | fooled | fooled_after_jpeg | fooled_after_bit | label_changes_jpeg | label_changes_bit |
|---|---|---|---|---|---|---|---|---|
| attn | aas_pgd | 1 | 300 | 1.000 | 0.650 | 0.700 | 0.353 | 0.393 |
| attn | aas_pgd | 2 | 300 | 1.000 | 0.817 | 0.913 | 0.187 | 0.137 |
| attn | aas_pgd | 4 | 300 | 1.000 | 0.993 | 1.000 | 0.007 | 0.000 |
| attn | bpda_bit | 1 | 300 | 0.440 | 0.087 | 1.000 | 0.363 | 0.570 |
| attn | bpda_bit | 2 | 300 | 0.847 | 0.320 | 1.000 | 0.540 | 0.173 |
| attn | bpda_bit | 4 | 300 | 1.000 | 0.870 | 1.000 | 0.160 | 0.000 |
| attn | bpda_jpeg | 1 | 300 | 0.990 | 0.993 | 0.727 | 0.003 | 0.370 |
| attn | bpda_jpeg | 2 | 300 | 1.000 | 1.000 | 0.957 | 0.003 | 0.120 |
| attn | bpda_jpeg | 4 | 300 | 1.000 | 1.000 | 1.000 | 0.000 | 0.010 |
| attn | pgd | 1 | 300 | 1.000 | 0.617 | 0.663 | 0.387 | 0.427 |
| attn | pgd | 2 | 300 | 1.000 | 0.723 | 0.840 | 0.280 | 0.247 |
| attn | pgd | 4 | 300 | 1.000 | 0.987 | 0.997 | 0.043 | 0.013 |
| attn | tr_both | 1 | 300 | 1.000 | 0.993 | 1.000 | 0.110 | 0.457 |
| attn | tr_both | 2 | 300 | 1.000 | 1.000 | 1.000 | 0.037 | 0.373 |
| attn | tr_both | 4 | 300 | 1.000 | 1.000 | 1.000 | 0.023 | 0.077 |
| base | bpda_bit | 1 | 300 | 0.397 | 0.133 | 1.000 | 0.307 | 0.617 |
| base | bpda_bit | 2 | 300 | 0.780 | 0.317 | 1.000 | 0.510 | 0.273 |
| base | bpda_bit | 4 | 300 | 0.997 | 0.793 | 1.000 | 0.313 | 0.023 |
| base | bpda_jpeg | 1 | 300 | 0.980 | 0.990 | 0.680 | 0.017 | 0.490 |
| base | bpda_jpeg | 2 | 300 | 1.000 | 1.000 | 0.867 | 0.007 | 0.250 |
| base | bpda_jpeg | 4 | 300 | 1.000 | 1.000 | 0.993 | 0.003 | 0.047 |
| base | pgd | 1 | 300 | 1.000 | 0.510 | 0.617 | 0.513 | 0.560 |
| base | pgd | 2 | 300 | 1.000 | 0.627 | 0.770 | 0.477 | 0.423 |
| base | pgd | 4 | 300 | 1.000 | 0.933 | 0.993 | 0.247 | 0.090 |
| base | tr_both | 1 | 300 | 0.997 | 0.993 | 0.997 | 0.113 | 0.433 |
| base | tr_both | 2 | 300 | 1.000 | 1.000 | 1.000 | 0.037 | 0.303 |
| base | tr_both | 4 | 300 | 1.000 | 1.000 | 1.000 | 0.030 | 0.050 |

## attn: Detection rate at 5 % false alarms

| attack | level | label change (JPEG) | Feature Squeezing (JPEG) | PASA-style (noise sensitivity) | LayerCAM consistency (JPEG) | ASA consistency (JPEG) |
|---|---|---|---|---|---|---|
| aas_pgd | 1 | 0.380 | 0.502 | 0.285 | 0.506 | 0.769 |
| aas_pgd | 2 | 0.230 | 0.284 | 0.194 | 0.489 | 0.668 |
| aas_pgd | 4 | 0.029 | 0.035 | 0.013 | 0.234 | 0.216 |
| all | 1 | 0.267 | 0.350 | 0.297 | 0.316 | 0.461 |
| all | 2 | 0.262 | 0.288 | 0.162 | 0.325 | 0.447 |
| all | 4 | 0.080 | 0.078 | 0.016 | 0.195 | 0.209 |
| bpda_bit | 1 | 0.398 | 0.531 | 0.392 | 0.364 | 0.523 |
| bpda_bit | 2 | 0.555 | 0.673 | 0.267 | 0.498 | 0.711 |
| bpda_bit | 4 | 0.176 | 0.239 | 0.033 | 0.300 | 0.442 |
| bpda_jpeg | 1 | 0.063 | 0.039 | 0.254 | 0.061 | 0.074 |
| bpda_jpeg | 2 | 0.036 | 0.016 | 0.080 | 0.069 | 0.047 |
| bpda_jpeg | 4 | 0.065 | 0.011 | 0.009 | 0.056 | 0.035 |
| pgd | 1 | 0.414 | 0.552 | 0.324 | 0.490 | 0.744 |
| pgd | 2 | 0.345 | 0.419 | 0.195 | 0.444 | 0.702 |
| pgd | 4 | 0.065 | 0.065 | 0.017 | 0.277 | 0.291 |
| tr_both | 1 | 0.161 | 0.141 | 0.240 | 0.164 | 0.206 |
| tr_both | 2 | 0.075 | 0.048 | 0.081 | 0.138 | 0.113 |
| tr_both | 4 | 0.056 | 0.032 | 0.009 | 0.108 | 0.056 |

## attn: AUROC

| attack | level | label change (JPEG) | Feature Squeezing (JPEG) | PASA-style (noise sensitivity) | LayerCAM consistency (JPEG) | ASA consistency (JPEG) |
|---|---|---|---|---|---|---|
| aas_pgd | 1 | 0.672 | 0.918 | 0.781 | 0.866 | 0.937 |
| aas_pgd | 2 | 0.589 | 0.846 | 0.687 | 0.843 | 0.902 |
| aas_pgd | 4 | 0.496 | 0.601 | 0.427 | 0.724 | 0.731 |
| all | 1 | 0.617 | 0.784 | 0.777 | 0.724 | 0.785 |
| all | 2 | 0.601 | 0.760 | 0.683 | 0.714 | 0.776 |
| all | 4 | 0.516 | 0.621 | 0.467 | 0.663 | 0.674 |
| bpda_bit | 1 | 0.677 | 0.896 | 0.832 | 0.762 | 0.832 |
| bpda_bit | 2 | 0.766 | 0.959 | 0.764 | 0.815 | 0.904 |
| bpda_bit | 4 | 0.572 | 0.781 | 0.481 | 0.759 | 0.823 |
| bpda_jpeg | 1 | 0.497 | 0.569 | 0.756 | 0.525 | 0.555 |
| bpda_jpeg | 2 | 0.498 | 0.568 | 0.652 | 0.496 | 0.568 |
| bpda_jpeg | 4 | 0.492 | 0.561 | 0.523 | 0.519 | 0.524 |
| pgd | 1 | 0.688 | 0.937 | 0.796 | 0.840 | 0.931 |
| pgd | 2 | 0.636 | 0.898 | 0.735 | 0.814 | 0.913 |
| pgd | 4 | 0.514 | 0.687 | 0.503 | 0.748 | 0.759 |
| tr_both | 1 | 0.550 | 0.598 | 0.718 | 0.629 | 0.669 |
| tr_both | 2 | 0.514 | 0.529 | 0.579 | 0.604 | 0.594 |
| tr_both | 4 | 0.504 | 0.476 | 0.400 | 0.564 | 0.535 |

## attn: AUROC over all attacks, with intervals

| level | label change (JPEG) | Feature Squeezing (JPEG) | PASA-style (noise sensitivity) | LayerCAM consistency (JPEG) | ASA consistency (JPEG) |
|---|---|---|---|---|---|
| 1 | 0.617 [0.603, 0.630] | 0.784 [0.757, 0.809] | 0.777 [0.746, 0.805] | 0.724 [0.697, 0.752] | 0.785 [0.763, 0.807] |
| 2 | 0.601 [0.589, 0.614] | 0.760 [0.731, 0.788] | 0.683 [0.653, 0.712] | 0.714 [0.688, 0.739] | 0.776 [0.752, 0.801] |
| 4 | 0.516 [0.508, 0.524] | 0.621 [0.586, 0.663] | 0.467 [0.430, 0.499] | 0.663 [0.637, 0.690] | 0.674 [0.644, 0.701] |

## attn: adaptive attacks, detection rate at 5 % false alarms

| attack | level | Feature Squeezing (JPEG) | Feature Squeezing (JPEG + bit) | PASA-style (noise sensitivity) | ASA consistency (JPEG) | ASA consistency (bit) | ASA consistency (JPEG + bit) |
|---|---|---|---|---|---|---|---|
| bpda_bit | 1 | 0.531 | 0.817 | 0.392 | 0.523 | 0.202 | 0.339 |
| bpda_bit | 2 | 0.673 | 0.658 | 0.267 | 0.711 | 0.116 | 0.334 |
| bpda_bit | 4 | 0.239 | 0.158 | 0.033 | 0.442 | 0.005 | 0.115 |
| bpda_jpeg | 1 | 0.039 | 0.323 | 0.254 | 0.074 | 0.144 | 0.126 |
| bpda_jpeg | 2 | 0.016 | 0.109 | 0.080 | 0.047 | 0.088 | 0.077 |
| bpda_jpeg | 4 | 0.011 | 0.008 | 0.009 | 0.035 | 0.027 | 0.016 |
| tr_both | 1 | 0.141 | 0.490 | 0.240 | 0.206 | 0.083 | 0.102 |
| tr_both | 2 | 0.048 | 0.397 | 0.081 | 0.113 | 0.097 | 0.090 |
| tr_both | 4 | 0.032 | 0.100 | 0.009 | 0.056 | 0.022 | 0.023 |

## attn: AUROC on attacks that did NOT fool the model

| attack | level | label change (JPEG) | Feature Squeezing (JPEG) | PASA-style (noise sensitivity) | LayerCAM consistency (JPEG) | ASA consistency (JPEG) |
|---|---|---|---|---|---|---|
| all | 1 | 0.501 | 0.821 | 0.777 | 0.670 | 0.734 |
| all | 2 | 0.496 | 0.884 | 0.840 | 0.748 | 0.775 |
| bpda_bit | 1 | 0.498 | 0.820 | 0.779 | 0.675 | 0.734 |
| bpda_bit | 2 | 0.496 | 0.884 | 0.840 | 0.748 | 0.775 |

## base: Detection rate at 5 % false alarms

| attack | level | label change (JPEG) | Feature Squeezing (JPEG) | PASA-style (noise sensitivity) | LayerCAM consistency (JPEG) | ASA consistency (JPEG) |
|---|---|---|---|---|---|---|
| all | 1 | 0.272 | 0.289 | 0.139 | 0.225 | 0.185 |
| all | 2 | 0.269 | 0.308 | 0.101 | 0.240 | 0.301 |
| all | 4 | 0.154 | 0.158 | 0.024 | 0.140 | 0.198 |
| bpda_bit | 1 | 0.322 | 0.401 | 0.154 | 0.286 | 0.245 |
| bpda_bit | 2 | 0.525 | 0.619 | 0.185 | 0.439 | 0.524 |
| bpda_bit | 4 | 0.323 | 0.337 | 0.051 | 0.285 | 0.380 |
| bpda_jpeg | 1 | 0.033 | 0.036 | 0.163 | 0.053 | 0.017 |
| bpda_jpeg | 2 | 0.040 | 0.010 | 0.051 | 0.036 | 0.040 |
| bpda_jpeg | 4 | 0.030 | 0.005 | 0.006 | 0.022 | 0.012 |
| pgd | 1 | 0.519 | 0.593 | 0.172 | 0.418 | 0.399 |
| pgd | 2 | 0.493 | 0.561 | 0.140 | 0.425 | 0.541 |
| pgd | 4 | 0.253 | 0.266 | 0.038 | 0.227 | 0.338 |
| tr_both | 1 | 0.138 | 0.117 | 0.084 | 0.147 | 0.061 |
| tr_both | 2 | 0.074 | 0.040 | 0.029 | 0.079 | 0.091 |
| tr_both | 4 | 0.038 | 0.030 | 0.007 | 0.033 | 0.075 |

## base: AUROC

| attack | level | label change (JPEG) | Feature Squeezing (JPEG) | PASA-style (noise sensitivity) | LayerCAM consistency (JPEG) | ASA consistency (JPEG) |
|---|---|---|---|---|---|---|
| all | 1 | 0.604 | 0.736 | 0.732 | 0.662 | 0.691 |
| all | 2 | 0.615 | 0.729 | 0.678 | 0.672 | 0.714 |
| all | 4 | 0.556 | 0.651 | 0.531 | 0.582 | 0.676 |
| bpda_bit | 1 | 0.638 | 0.809 | 0.735 | 0.712 | 0.719 |
| bpda_bit | 2 | 0.742 | 0.914 | 0.730 | 0.819 | 0.857 |
| bpda_bit | 4 | 0.638 | 0.809 | 0.531 | 0.755 | 0.803 |
| bpda_jpeg | 1 | 0.493 | 0.618 | 0.744 | 0.521 | 0.557 |
| bpda_jpeg | 2 | 0.490 | 0.568 | 0.674 | 0.502 | 0.515 |
| bpda_jpeg | 4 | 0.483 | 0.550 | 0.549 | 0.411 | 0.525 |
| pgd | 1 | 0.742 | 0.918 | 0.774 | 0.808 | 0.857 |
| pgd | 2 | 0.725 | 0.908 | 0.747 | 0.808 | 0.874 |
| pgd | 4 | 0.605 | 0.779 | 0.606 | 0.687 | 0.796 |
| tr_both | 1 | 0.542 | 0.599 | 0.675 | 0.605 | 0.630 |
| tr_both | 2 | 0.505 | 0.524 | 0.562 | 0.559 | 0.609 |
| tr_both | 4 | 0.497 | 0.467 | 0.438 | 0.474 | 0.580 |

## base: AUROC over all attacks, with intervals

| level | label change (JPEG) | Feature Squeezing (JPEG) | PASA-style (noise sensitivity) | LayerCAM consistency (JPEG) | ASA consistency (JPEG) |
|---|---|---|---|---|---|
| 1 | 0.604 [0.590, 0.618] | 0.736 [0.707, 0.765] | 0.732 [0.699, 0.769] | 0.662 [0.637, 0.689] | 0.691 [0.660, 0.725] |
| 2 | 0.615 [0.600, 0.629] | 0.729 [0.700, 0.757] | 0.678 [0.648, 0.709] | 0.672 [0.643, 0.701] | 0.714 [0.683, 0.744] |
| 4 | 0.556 [0.542, 0.569] | 0.651 [0.617, 0.685] | 0.531 [0.499, 0.564] | 0.582 [0.554, 0.611] | 0.676 [0.647, 0.706] |

## base: adaptive attacks, detection rate at 5 % false alarms

| attack | level | Feature Squeezing (JPEG) | Feature Squeezing (JPEG + bit) | PASA-style (noise sensitivity) | ASA consistency (JPEG) | ASA consistency (bit) | ASA consistency (JPEG + bit) |
|---|---|---|---|---|---|---|---|
| bpda_bit | 1 | 0.401 | 0.472 | 0.154 | 0.245 | 0.182 | 0.249 |
| bpda_bit | 2 | 0.619 | 0.428 | 0.185 | 0.524 | 0.108 | 0.283 |
| bpda_bit | 4 | 0.337 | 0.189 | 0.051 | 0.380 | 0.025 | 0.165 |
| bpda_jpeg | 1 | 0.036 | 0.250 | 0.163 | 0.017 | 0.129 | 0.120 |
| bpda_jpeg | 2 | 0.010 | 0.149 | 0.051 | 0.040 | 0.101 | 0.092 |
| bpda_jpeg | 4 | 0.005 | 0.024 | 0.006 | 0.012 | 0.029 | 0.026 |
| tr_both | 1 | 0.117 | 0.277 | 0.084 | 0.061 | 0.039 | 0.048 |
| tr_both | 2 | 0.040 | 0.249 | 0.029 | 0.091 | 0.035 | 0.030 |
| tr_both | 4 | 0.030 | 0.067 | 0.007 | 0.075 | 0.018 | 0.030 |

## base: AUROC on attacks that did NOT fool the model

| attack | level | label change (JPEG) | Feature Squeezing (JPEG) | PASA-style (noise sensitivity) | LayerCAM consistency (JPEG) | ASA consistency (JPEG) |
|---|---|---|---|---|---|---|
| all | 1 | 0.504 | 0.711 | 0.683 | 0.636 | 0.622 |
| all | 2 | 0.502 | 0.798 | 0.737 | 0.747 | 0.749 |
| bpda_bit | 1 | 0.496 | 0.707 | 0.684 | 0.630 | 0.620 |
| bpda_bit | 2 | 0.502 | 0.798 | 0.737 | 0.747 | 0.749 |