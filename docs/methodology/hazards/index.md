# Hazard and vulnerability models

This section describes, for each type of hazard, how physical risk is modelled in physrisk. Each page has the same
structure:

- **Modelling approaches**: a short review of approaches used in practice, for context. This follows in particular
  {cite}`ebf2026hazards` and is not a description of physrisk.
- **Modelling in physrisk**: the model form used for the hazard, the hazard indicators it requires and the vulnerability
  models provided. This is the description of what is implemented.
- **Data sources**: the public-domain data sets available in physrisk and how commercial or proprietary data are used.

physrisk is designed to be used with public-domain data, commercial data or a combination of the two, and users
commonly add commercial or proprietary hazard data alongside the public-domain data sets. What can be modelled is
therefore determined by the model forms that physrisk implements rather than by the data sets that are publicly
available. There are three model forms, each defined by the type of vulnerability curve in the vulnerability
configuration:

| Model form | Curve type | Hazard indicator | Described in |
| --- | --- | --- | --- |
| Acute, return-period-based | `indicator/piecewise_linear` | Hazard intensity (e.g. flood depth, wind speed) for a set of return periods | {numref}`sec-return-period-based` |
| Chronic, threshold-based | `threshold/piecewise_linear` | Time per year for which a quantity is above or below a set of thresholds | {numref}`sec-chronic-vulnerability` |
| Probability of occurrence | `occurrence_probability` | Annual probability of occurrence of a damaging event | Damage given occurrence, applied to the annual probability |

The table below summarises the hazards covered, the model forms used and the data available.

| Hazard | Model form | Public-domain data in physrisk | Commercial and proprietary data |
| --- | --- | --- | --- |
| {ref}`Inundation <sec-inundation>` (riverine, coastal, pluvial) | Acute, return-period-based | Riverine: WRI Aqueduct, TU Delft, JRC. Coastal: WRI Aqueduct. Standard of protection: FLOPROS | JBA Risk Management via API (riverine, pluvial and optionally coastal); other providers' flood depths. Pluvial inundation uses commercial data only |
| Wind (tropical cyclone, extratropical storm) | Acute, return-period-based | IRIS tropical cyclone; WISC European windstorm | Commercial wind speed return-period data |
| Heat (changing temperature, heat stress) | Chronic, threshold-based | OS-Climate indicators derived from downscaled CMIP6 data; water temperature | Commercial heat indicators |
| Drought | Chronic, threshold-based | OS-Climate SPEI-based indicators | Commercial drought indicators |
| Water stress | Chronic | WRI Aqueduct 4.0 | – |
| Wildfire | Probability of occurrence | – | Commercial probability of fire |
| Hail | Probability of occurrence | – | Commercial large-hail indicators |
| Subsidence | Probability of occurrence | Land subsidence rate (groundwater-related) | Probability of shrink-swell subsidence |
| Landslide | Probability of occurrence | – | Probability of (precipitation-induced) landslide |

```{toctree}
:maxdepth: 2

inundation
drought
heat
water
disaggregation
```
