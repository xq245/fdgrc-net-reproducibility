# Minimal Reproducibility Package

This directory contains a minimal, public reproducibility package for the
paper's core method. It is not a full open-source release of the internal
project and does not include processed regional sound-speed data, trained model
weights, private experiment scripts, or server-specific paths.

## Project Overview

The study predicts three-dimensional ocean sound-speed fields in an equatorial
Pacific region using a 60-day history of prior sound-speed fields. The final
method, FDGRC-Net, combines a ConvLSTM-60d base predictor with a full-depth
dynamic temperature-gradient mask and a residual correction network.

This package exposes the method-level components needed to inspect and
reimplement the core workflow:

- `models/convlstm.py`: ConvLSTM-60d backbone definition.
- `models/fdgrc_net.py`: FDGRC-Net residual correction module.
- `models/mask_generator.py`: dynamic full-depth gradient mask generation.
- `utils/sound_speed.py`: compact sound-speed calculation utility.
- `configs/example.yaml`: example non-private configuration.

## Relation to the Paper Method

The paper's ConvLSTM-60d baseline corresponds to `ConvLSTM60dBackbone`.
The final FDGRC-Net method uses:

1. a frozen ConvLSTM-60d base prediction,
2. a dynamic mask derived from the previous-day regional temperature profile,
3. `FDGRCResidualCorrector`, which predicts a residual and applies it through
   the depth-dependent mask.

The dynamic mask follows the paper's full-depth gradient-guided design:

- compute a regional mean temperature profile;
- compute absolute vertical temperature gradients using physical, nonuniform
  depth spacing;
- map interval gradients back to the 40 retained depth levels;
- apply Gaussian smoothing with `sigma=1` depth level;
- normalize over the selected depth range, with full-depth normalization used
  when `search_min_m` and `search_max_m` are omitted;
- apply the soft-mask scaling `clip(normalized_gradient / tau, 0, 1)^gamma`.

## Data Source

The source reanalysis product used by the study is:

- Copernicus Marine GLORYS12V1
- Product identifier: `GLOBAL_MULTIYEAR_PHY_001_030`

Users should download the relevant temperature and salinity variables from
Copernicus Marine according to the product documentation and license terms.
This package does not redistribute any Copernicus data or processed regional
arrays.

## Data Download Guidance

Use the official Copernicus Marine Data Store or Copernicus Marine Toolbox to
download daily fields for the study period and region of interest. A typical
workflow is:

1. Register for Copernicus Marine access.
2. Locate `GLOBAL_MULTIYEAR_PHY_001_030`.
3. Select temperature, salinity, depth, latitude, longitude, and time variables.
4. Download the daily fields for the target region and date range.
5. Convert longitudes and crop the region consistently before deriving
   sound-speed fields.

The manuscript's processed regional `.npy` files are not included here.

## Sound-Speed Calculation Flow

A reproducible processing pipeline should:

1. read GLORYS12 temperature and salinity fields;
2. align the variables on the same depth, latitude, longitude, and time grid;
3. compute sound speed at each valid ocean voxel;
4. keep a valid-ocean mask rather than filling land or missing values with
   zeros;
5. normalize sound-speed fields using training-period statistics only;
6. provide model inputs with shape `[batch, 60, 2, depth, latitude, longitude]`,
   where channel 0 is normalized sound speed and channel 1 is the valid mask.

`utils/sound_speed.py` provides a compact empirical sound-speed utility for
method reproduction. Users should ensure that the chosen temperature and
salinity definitions match the downloaded product metadata.

## Model Training Flow

The training flow is:

1. Build daily sound-speed fields and valid masks.
2. Split dates chronologically into training, validation, and test periods.
3. Train `ConvLSTM60dBackbone` using 60-day input windows and next-day
   sound-speed targets.
4. Select the ConvLSTM checkpoint using validation loss only.
5. Freeze the selected ConvLSTM.
6. Train `FDGRCResidualCorrector` using the frozen base predictions, the last
   input day, and the dynamic full-depth gradient mask.
7. Select the FDGRC-Net residual checkpoint using validation loss only.

No checkpoint files are provided in this package.

## Test Flow

The evaluation flow is:

1. Load the frozen ConvLSTM-60d and FDGRC-Net residual modules.
2. For each test day, generate the dynamic mask from the previous-day
   temperature profile.
3. Run the ConvLSTM base predictor.
4. Run the residual corrector and apply the mask-gated residual.
5. Denormalize predictions back to m/s.
6. Compute masked metrics over valid ocean voxels.

The same target dates, normalization statistics, valid mask, and physical depth
levels should be used across methods.

## Scope and Limitations

This package is intended to address method transparency and enable independent
implementation of the core algorithmic components. It does not enable bitwise
reproduction of the paper's internal experiments because the processed regional
sound-speed dataset, model weights, and private experiment logs are not
distributed.

