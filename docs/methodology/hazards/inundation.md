(sec-inundation)=

# Inundation

Inundation (flood) comprises:

- Riverine (fluvial): rivers overtopping their banks as a result of extreme precipitation and runoff upstream;
- Coastal: storm surge on top of a rising mean sea level;
- Pluvial (surface water): extreme rainfall exceeding the capacity of the ground and drainage systems, independently of
  rivers or the sea;
- Groundwater: rising water tables.

This section first summarises modelling approaches in the wider literature and then describes how inundation is
modelled in physrisk as well as the sources of data used.

(sec-inundation-approaches)=

## Modelling approaches

:::{note}
This section is a short review of approaches used in practice, drawing on the European Banking Federation's review of
good practices for physical risk modelling in {cite}`ebf2026hazards` in particular. The approaches used in physrisk are
described in {ref}`sec-inundation-physrisk`.
:::

**Hazard modelling.** Riverine, coastal and pluvial inundation are commonly modelled as rapid-onset (acute) hazards,
combining flood depths for a set of return periods (e.g. 10, 20, 50, 100, 200 and 1000 years) with depth-damage curves.
Flood depths are sometimes combined with rates of flow. The set of return periods needs to be granular enough to
capture the shape of the exceedance curve {cite}`WardEtAl:2011`. Flood models typically comprise:

1. a hydrological component, modelling the occurrence of extreme precipitation under current or future climates and
   transforming this into river discharges (runoff modelling) in the riverine case, or modelling storm surge in the
   coastal case; and
2. a hydraulic component (inundation mapping), modelling the spread and accumulation of water using 1D or 2D hydraulic
   models of water flow.

Forward-looking coastal inundation models need to account for the effect of sea-level rise on the baseline water level
against which storm surge occurs. 'Bathtub' models, which do not model water flow, are generally confined to first-pass
coastal inundation assessments and are less suitable for riverine and pluvial inundation. Some vulnerability models
take flow velocity into account as well as depth.

**Spatial resolution.** Flood risk varies materially over small distances as a result of local topography and flow
features, and residential buildings may be only 5–10 m across. Models used for site-level assessment therefore
typically have a resolution of around 30 m or finer {cite}`ebf2026hazards`. Coarser global models (around 1 km) are
better suited to identifying exposed regions than to estimating the flood depth at a specific asset.

**Flood protection.** Flood hazard data sets often give 'unprotected' flood depths, which are combined with data on the
standard of protection (the return period of the event that defences are designed to withstand) for different regions.
FLOPROS {cite}`scussolini2016flopros` is a public-domain global database of flood protection standards.

**Hazard data sources.** 'Official' high-resolution riverine flood maps exist for many jurisdictions, in many cases
produced in response to the EU Floods Directive (2007/60/EC), although these may be limited to the current climate and
to the most economically important areas. Notable public-domain models with wider coverage are the World Resources
Institute (WRI) Aqueduct flood model {cite}`WardEtAl:2020,wri2020aqueduct` (global, approximately 1 km resolution),
the TU Delft pan-European models {cite}`PaprotnyEtAl:2016,essl2016rain` (approximately 100 m resolution) and the
European Commission Joint Research Centre (JRC) pan-European maps {cite}`DottoriEtAl:2016,jrc2018river`
(approximately 100 m resolution, current climate only). By contrast, public-domain *pluvial* flood models with the
coverage and resolution needed for physical risk assessment are largely unavailable.

Specialist vendors maintain global riverine, pluvial and coastal flood models for current and future climates,
comprising both hydrological and hydraulic components, often at resolutions sufficient to model street-level
inundation. Examples include [JBA Risk Management](https://www.jbarisk.com/) and [Fathom](https://www.fathom.global/).
Even where model components are in the public domain, inputs such as sufficiently high-resolution digital terrain
models may be commercial, and the cost of curating a flood model can be high {cite}`ebf2026hazards`.

**Vulnerability modelling.** The main sources of flood depth-damage functions are:

- the JRC global flood depth-damage functions {cite}`huizinga2017global`: a useful baseline, though with relatively few
  asset types;
- the US Federal Emergency Management Agency (FEMA) Hazus flood model {cite}`fema2025hazusa`: highly granular curves,
  derived mainly from US Army Corps of Engineers data. Although US-centric, they are arguably applicable to regions with
  similar construction standards. The Hazus documentation also specifies an approach for modelling downtime;
- FLEMO, developed by GFZ Potsdam {cite}`thieken2008development`;
- the Multi-Coloured Manual {cite}`Multicoloured:2025`, a commercial resource, but a prominent and relatively
  inexpensive one.

Beyond physical damage, recent empirical work provides a basis for modelling business interruption: using survey data
from the 2021 floods in the Netherlands, {cite}`endendijk2024enhancing` estimate functions relating flood hazard
characteristics, such as depth, to the length of business interruption.

(sec-inundation-physrisk)=

## Modelling in physrisk

**Model form.** Inundation is modelled as an acute hazard using the return-period-based approach of
{numref}`sec-return-period-based`, in the discrete form of {numref}`sec-discrete-acute-vulnerability`. Riverine,
coastal and pluvial inundation are separate hazard types (`RiverineInundation`, `CoastalInundation` and
`PluvialInundation`). For each, the hazard indicator `flood_depth` gives the flood depth (in metres) for a set of return
periods, for a given scenario and year. The exceedance curve of flood depth is converted into a set of probability bins
as in {numref}`table-hazard-data`, and a vulnerability curve maps each depth to an impact, typically damage as a
fraction of total insurable value. Vulnerability curves are defined in configuration, either as mean damage curves
(curve type `indicator/piecewise_linear`) or as distributions that capture uncertainty in the damage at a given depth
(see {doc}`/user_guide/vulnerability/vulnerability_config`).

Because the model form is the same whatever the source of flood data, any data set that gives flood depths for a set of
return periods can be used, whether public-domain, commercial or proprietary (see {ref}`sec-inundation-data`).

(sec-inundation-protection)=
**Flood protection.** For riverine and coastal inundation, a regional standard of protection is applied, given by the
indicator `flood_sop` as a return period $\tau_{\text{SoP}}$ in years. A standard of protection can also be specified
for an individual asset, in which case the higher of the regional and asset-specific values is used. The standard of
protection is converted into a protected depth, $d_{\text{SoP}}$, below which the asset is assumed not to flood. By
default, the protected depth is taken from the *historical* exceedance curve, $h_{\text{hist}}$:

$$
d_{\text{SoP}} = h_{\text{hist}}(\tau_{\text{SoP}}) .
$$ (eq-flood-protected-depth)

That is, defences are assumed to protect against a fixed depth. As the climate changes, the return period of that
depth can fall, so the defences may be overtopped more often. Alternatively, protection can be assumed to keep pace
with climate change (a constant return period of protection), in which case $d_{\text{SoP}}$ is taken from the future
exceedance curve. In both cases, the future exceedance curve is truncated at $d_{\text{SoP}}$: events with a depth
below the protected depth cause no flooding, while events above it are assigned their full unprotected depth.

**Vulnerability models.** Which vulnerability curve is used for an asset depends on what is known about it and is
subject to configuration. By default:

- **Assets with a known occupancy.** Where an asset's occupancy (and optionally its construction type, number of
  storeys and basement) is specified using Open Exposure Data (OED) codes, the OED codes are mapped to Hazus flood
  curves {cite}`fema2025hazusa` for structure and contents. This gives curves specific to the occupancy (see
  {doc}`/user_guide/vulnerability/vulnerability_functions/inundation_hazus/onboard`). The Hazus team have been so
  helpful as to provide an extract of their curve set for use in physrisk.
- **Assets with an unknown occupancy.** Where the occupancy is not known, the JRC depth-damage curves
  {cite}`huizinga2017global` are used by default. These give damage for residential, commercial and industrial
  buildings by continent, and therefore depend only on the broad type and location of the asset (see
  {doc}`/user_guide/vulnerability/vulnerability_functions/inundation_jrc/onboard`). Alternatively, an average of the
  Hazus curves can be used.
- **Thermal power generating assets.** These have a specific treatment, described below.

**First finished floor.** Hazus curves give damage as a function of the depth of water above the *first finished floor*
of the building: the lowest floor finished as living or working space, which is typically the ground floor (a basement
is not counted). Flood depths in hazard data sets, in contrast, are depths above local ground level. physrisk therefore
shifts each Hazus curve by the height of the first finished floor above ground level, so that it can be applied to the
flood depth from the hazard data. This height is an asset property that defaults to 0.305 m (1 ft), so that, by
default, a flood depth of 0.305 m above ground level corresponds to the zero-depth point of the Hazus curve.

**Configuration.** This behaviour can be configured: the vulnerability curves themselves are defined in the
vulnerability configuration, and calculation settings determine whether OED codes are mapped to Hazus curves at all and
how assets with an unknown occupancy are treated. Curves specified for particular OED codes in the vulnerability
configuration take priority over the automatic mapping to Hazus curves, so that users can substitute their own curves
for specific occupancies.

**Thermal power generating assets.** When flood water inundates a thermal power plant, operations are disrupted by
damage to infrastructure and/or mechanical failure. physrisk implements the flood module described in
{cite}`LuoEtAl:2021,luo2023framework`.

The hazard indicators and the treatment of flood protection are the same as for other assets. The model uses the
riverine or coastal flood depth for each return period, taken as the highest depth within the area of the generation
unit[^power-area], and a protected depth taken from the current-climate curve as in {eq}`eq-flood-protected-depth`. The
difference is that the standard of protection is specific to the asset, reflecting the design of the plant, rather than
the regional (FLOPROS) standard: thermal power plants are assumed to be designed to withstand the 250-year flood in the
current climate, and nuclear plants the 10,000-year flood.

The vulnerability is given by a disruption curve: the number of inoperable days in a year as a function of flood depth,
for depths above the protected depth. The curve depends on the combination of generation technology (gas or steam
turbine) and cooling system (dry, recirculating or once-through). Where the turbine or cooling system is not specified
for the asset, the largest number of inoperable days across the possible curves is used.

The output is a discrete probability distribution of disruption from riverine or coastal inundation: the probability,
under the climate-conditioned projection, that the operations of the generation unit are disrupted for a given fraction
of the year.

(sec-inundation-data)=
## Data sources

physrisk is designed to be used with public-domain data, commercial data or a combination of the two, and users
commonly add commercial or proprietary hazard data alongside the public-domain data sets. A type of inundation for
which no public-domain data set is available can therefore still be modelled.

### Public-domain data sets

| Hazard type | Data set | Resolution | Notes |
| --- | --- | --- | --- |
| Riverine, coastal | WRI Aqueduct {cite}`WardEtAl:2020,wri2020aqueduct` | ~1 km | Global; historical and climate-conditioned projections[^wri-current-climate]. Riverine: projections from several climate models. Coastal: with and without subsidence; percentiles of sea-level rise |
| Riverine | TU Delft {cite}`PaprotnyEtAl:2016` | ~100 m | Pan-European; unprotected depths; historical and climate-conditioned projections |
| Riverine | JRC {cite}`DottoriEtAl:2016,jrc2018river` | ~100 m | Pan-European; current climate only |
| Riverine, coastal | FLOPROS {cite}`scussolini2016flopros` | Regional | Standard of protection (`flood_sop`) |

There is no public-domain pluvial inundation data set in physrisk.

### Commercial and proprietary data

**JBA Risk Management.** physrisk can retrieve flood data directly from the
[JBA Risk Management](https://www.jbarisk.com/) API, for users with a JBA API key. When the API is enabled, requests for
riverine and pluvial inundation (and optionally coastal inundation) are sent to the JBA API, unless a specific data set
is requested. JBA provides flood depths for a set of return periods, together with its own standards of protection, for
the historical climate and for CMIP6 scenarios (SSP1-2.6, SSP2-4.5 and SSP5-8.5) over 30-year periods centred on 2030,
2050 and 2080. Because JBA charges per location requested, results are cached so that each location is requested only
once.

**Pluvial inundation.** Although no public-domain pluvial data set is available, pluvial inundation can be modelled
using commercial data such as JBA's. Pluvial flood depths are used in the same model as riverine and coastal flood
depths, so no change to the vulnerability models is needed: the same depth-damage curves apply.

**Other data.** Commercial or proprietary flood data from other providers, or a user's own models, can be added in the
same way, provided they give flood depths for a set of return periods (see
{doc}`/user_guide/hazard_indicators/hazard_indicators`).

[^power-area]: As for other assets, the area over which hazard data are taken is given by the asset's geometry, which
    is an asset property. For power generating assets with no geometry specified, a default buffer of radius 1 km
    around the asset location is used.

[^wri-current-climate]: By default, the current climate is represented by the 2030 curve of the climate-conditioned
    projection rather than by the WRI historical data set. This avoids discontinuities between the historical data
    set, which is derived using different model inputs, and the projections. It applies wherever a current-climate
    curve is needed, for example in applying standards of protection and in the model for thermal power generating
    assets.
