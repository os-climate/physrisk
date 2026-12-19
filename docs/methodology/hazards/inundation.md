# Inundation

## Hazard models

Inundation is modelled as an acute risk using the approach of {numref}`sec-discrete-acute-vulnerability`. Hazard models
compatible with this method provide inundation depths for different annual probabilities of occurrence – or
equivalently return periods. The need for sufficient granularity in the set of return periods is discussed in
{cite}`WardEtAl:2011`.

Inundation comprises three types:

- Coastal
- Pluvial
- Riverine (aka Fluvial)

A number of hazard models are available, both public-domain and commercial (see
{doc}`/user_guide/hazard_indicators/hazard_indicators`). The World Resources Institute (WRI) Aqueduct flood model
{cite}`WardEtAl:2020` is a notable public-domain global flood model, comprising coastal and riverine inundation, which
has relatively high return-period granularity. The data set is based on the modelling approach of {cite}`WardEtAl:2013`.
The WRI data set has a spatial resolution of approximately 1 km at the equator.

Higher resolution public-domain sets are available, albeit the ones we are aware of for Europe – and have on-boarded
into OS-Climate – cover limited geographical regions. TU Delft provide a pan-European set {cite}`PaprotnyEtAl:2016` with
a 100 m resolution, covering riverine and coastal hazards. The European Commission Joint Research Centre data catalogue
includes a 90 m resolution map, but is restricted to current climate {cite}`DottoriEtAl:2016`.

Commercial flood models provide global coastal, pluvial and riverine hazard maps and event sets with resolution
sufficient to model street-level inundation (approx. 5 m resolution or finer). OS-Climate provides connectors for
certain model-providers, to facilitate integration of commercial alongside public-domain models. Examples of specialist
flood providers who maintain APIs are [JBA Risk Management](https://www.jbarisk.com/) and
[Fathom](https://www.fathom.global/).

## Vulnerability models

Notable sources of vulnerability curves are:

- FEMA Hazus {cite}`fema2025hazusa`, who kindly provided an extract of their curve set (see
  {doc}`/user_guide/vulnerability/vulnerability_functions/inundation_hazus/onboard`) for access and use.
- A European Commission Joint Research Centre (JRC) model {cite}`huizinga2017global` (see
  {doc}`/user_guide/vulnerability/vulnerability_functions/inundation_jrc/onboard`).
- (Commercial) The Multi Coloured Manual {cite}`Multicoloured:2025`, Middlesex University.

### Thermal power generation projects

When flood water inundates a thermal power plant, operations are disrupted due to infrastructure damage and/or
mechanical failure. The flood module described in {cite}`LuoEtAl:2021,luo2023framework` is implemented in the
*physrisk* library. The inputs are:

- The highest flood water depth per return period due to either coastal or riverine inundation in a buffer zone with a
  radius of 0.01 arc degrees around the geolocation of the generation unit. It allows to derive:
  - a discrete exceedance probability curve for flood water depth in a climate-conditioned projection;
  - a designed flood protection level defined as the flood water depth interpolated from a baseline for a return period
    equal to either $10000$ years for nuclear plants and $250$ years otherwise. Setting the baseline to the historical
    scenario did not provide satisfactory results. Hence, we rather opt for the year $2030$ associated with the selected
    climate-conditioned projection.
- The disruption curve estimating the number of inoperable days in a year from flood water depth provided that it
  exceeds the designed flood protection level. It depends on the power production technology, more precisely, the
  combination of generation technology (gas or steam) and cooling system (dry, recirculating or once-through). The
  maximum number of inoperable days interpolated for a given flood water depth across potential disruption curves is
  chosen when turbine and/or cooling system is not provided as an asset archetype.

The output is a discrete disruption probability curve due to the assessed flood risk, that is, either riverine or
coastal inundation. It provides the probability in a future projection that the operations of the generation unit are
disrupted for a given period expressed as a year fraction.
