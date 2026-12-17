# Sidereal visibility averaging

This package allows you to average visibilities from interferometers for similar baseline coordinates, when combining multiple observations centered on the same pointing center. This reduces the total number of visibilities and therefore helps saving disk space and computational time during imaging. 
The code is currently only written for LOFAR data but may be adjusted for other instruments as well.

Install with ```pip install sidereal-visibility-avg```

### Basic examples

Without additional flags: \
```sva --msout <MS_OUTPUT_NAME> *.ms```

With baseline-dependent averaging (BDA) in time, for a given resolution (arcsec) and field of view (deg):\
```sva --msout <MS_OUTPUT_NAME> --bda --resolution 0.3 --fov_diam 0.3 *.ms```

### What the code does

1) Make a MeasurementSet template based on all input MS in Local Sidereal Time (LST).

2) Map baselines from input MS to output MS.
    This step makes *baseline_mapping directories with the baseline mappings.

3) Interpolate new UVW data with nearest neighbours.

4) Make new mapping between input MS and output MS, using only UVW data points.

5) Combine measurement sets in the template.
The averaging of visibilities is done with a weighted average, using the FLAG and WEIGHT_SPECTRUM columns.

See de Jong et al. (2025; https://arxiv.org/pdf/2501.07374) for more details.
